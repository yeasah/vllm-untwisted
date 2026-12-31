"""What a directory of KV benchmark results says: quality paired against `auto`, capacity and
speed against the rungs the appliance prices them by.

Pure: result documents in, tables out. Pairs only what pairs -- the same stack (by identity,
not by name: a venv rebuilt under the same name is another stack), model and instrument --
since a change of stack alone flips items (0.28 -> 0.35 flipped 24 of 500 `auto` items in the
plugin's grid; 0.30 -> 0.35, 3 of 500).

Beside each measured ratio stands the constant the appliance assumes for it
(`facts.KV_DTYPE_BYTES`, `facts.kv_decode_time`), which is what a bump gate checks.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from vllm_untwisted import facts as F

#: Identity fields that make two stacks the same stack: the software and the card.
STACK_FIELDS = ("pkg.", "gpu")
#: A paired difference at or below this is marked.
ALPHA = 0.05


def load(directory: Path) -> list[dict]:
    out = []
    for p in sorted(Path(directory).glob("*.json")):
        try:
            doc = json.loads(p.read_text())
        except ValueError:
            continue
        if isinstance(doc, dict) and "request" in doc:
            doc["_file"] = p.name
            doc["_dir"] = str(p.parent)
            out.append(doc)
    return out


#: Identity fields left out of a stack's, by the reader's choice (`report(ignore=...)`): an
#: editable plugin committed mid-sweep is another stack by default, which for a bf16 model
#: the plugin barely touches is stricter than the question needs.
IGNORED: tuple[str, ...] = ()


def stack_id(doc: dict) -> str:
    ident = doc.get("identity") or {}
    keep = {k: v for k, v in ident.items()
            if k.startswith(STACK_FIELDS) and not k.startswith(IGNORED or ("\0",))}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:8]


def stack_label(doc: dict) -> str:
    ident = doc.get("identity") or {}
    v = ident.get("pkg.vllm", "?")
    c = ident.get("pkg.vllm.commit", "")[:9]
    return f"vllm {v.split('+')[0]}" + (f" @{c}" if c else "") + f" [{stack_id(doc)}]"


def mcnemar(a: list[int], b: list[int]) -> tuple[int, int, float]:
    """Two-sided exact McNemar over paired per-item correctness: (lost, gained, p)."""
    lost = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    gained = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = lost + gained
    if not n:
        return lost, gained, 1.0
    p = 2 * sum(math.comb(n, k) for k in range(min(lost, gained) + 1)) / 2**n
    return lost, gained, min(1.0, p)


#: What a cell may vary about its KV cache and still pair with plain `auto`: the format and
#: what is done to the cache's inputs. Everything else -- the stack, the model, the
#: instrument, the schedule, eager or graphs -- must match.
CACHE_KEYS = ("kv", "native_layers", "qk_balance")
#: Engine options that are the cache's too: pairing ignores them, a row names them.
CACHE_ENGINE_KEYS = ("kv_cache_dtype_skip_layers", "attention_backend")


def _setting(req: dict) -> str:
    """A request less its cache: what two cells must share to be compared."""
    rest = {k: v for k, v in req.items() if k not in CACHE_KEYS}
    if "engine" in rest:
        rest["engine"] = {k: v for k, v in rest["engine"].items() if k not in CACHE_ENGINE_KEYS}
    return json.dumps(rest, sort_keys=True)


def _cache(req: dict) -> str:
    """The cache a row is: its format, and what was done to it."""
    bits = []
    if req.get("native_layers") is not None:
        bits.append("native " + (",".join(map(str, req["native_layers"])) or "none"))
    if req.get("qk_balance"):
        bits.append("qk" + ("" if req["qk_balance"] is True else f"/{req['qk_balance']}"))
    for k in CACHE_ENGINE_KEYS:
        v = (req.get("engine") or {}).get(k)
        if v is not None:
            bits.append(" ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v))
    return req["kv"] + (f" ({', '.join(bits)})" if bits else "")


def _plain(req: dict) -> bool:
    return (req.get("native_layers") is None and not req.get("qk_balance")
            and not any((req.get("engine") or {}).get(k) for k in CACHE_ENGINE_KEYS))


def _variant(req: dict) -> str:
    if req.get("instrument") in ("gsm8k", "niah") and req.get("eager") is False:
        return " (graphs)"
    return ""


def _instrument(req: dict) -> str:
    if req["instrument"] == "gsm8k":
        return f"GSM8K {req.get('shots', 5)}-shot"
    if req["instrument"] == "kld":
        return f"KL from 16-bit, {req.get('windows', 8)}x{req['ctx'] // 1024}K of wikitext"
    if req["instrument"] == "niah":
        return f"needles {req.get('needles', 16)}x @{req['ctx'] // 1024}K"
    return req["instrument"]


def groups(docs: list[dict], instruments: tuple[str, ...]) -> dict[tuple, list[dict]]:
    """Comparable cells: one stack, one model, one setting, every format run under it."""
    out: dict[tuple, list[dict]] = defaultdict(list)
    for d in docs:
        req = d["request"]
        if req.get("instrument") in instruments and "result" in d:
            out[(stack_id(d), req["model"], req.get("revision"), _setting(req))].append(d)
    return out


def _order(kv: str) -> tuple:
    from vllm_untwisted.kvbench.plan import ALL

    return (ALL.index(kv) if kv in ALL else len(ALL), kv)


def quality(docs: list[dict]) -> list[str]:
    lines = []
    for _, cells in sorted(groups(docs, ("gsm8k", "niah")).items(),
                           key=lambda kv: _title(kv[1][0])):
        cells.sort(key=lambda d: (_order(d["request"]["kv"]), _cache(d["request"])))
        base = next((d for d in cells if d["request"]["kv"] == "auto" and _plain(d["request"])), None)
        lines.append(_title(cells[0]))
        lines.append(f"  {'kv':36} {'n':>5} {'acc':>7} {'vs auto':>8} {'lost':>5} {'gain':>5} {'p':>8}")
        for d in cells:
            r = d["result"]
            row = f"  {_cache(d['request']):36} {r['n']:5} {r['acc']:7.2%}"
            if base is not None and d is not base and len(base["result"]["items"]) == len(r["items"]):
                lost, gained, p = mcnemar(base["result"]["items"], r["items"])
                mark = " *" if p <= ALPHA else ""
                row += (f" {r['acc'] - base['result']['acc']:+8.2%} {lost:5} {gained:5} "
                        f"{p:8.1e}{mark}")
            lines.append(row)
        if base is None:
            lines.append("  (no auto in this setting: nothing paired)")
        elif base["result"]["acc"] < 0.05:
            lines.append("  !! auto scores under 5%: the instrument is not working on this model")
        lines.append("")
    return lines


def _title(d: dict) -> str:
    req = d["request"]
    model = req["model"] + (f"@{req['revision']}" if req.get("revision", "main") != "main" else "")
    return f"{_instrument(req)}{_variant(req)} -- {model} -- {stack_label(d)}"


def capacity(docs: list[dict]) -> list[str]:
    """KV tokens at one budget against `auto`'s, split in two: tokens per GiB of cache (what
    a format's bytes a token buy) and the cache's GiB (what its backend leaves it -- FlashInfer
    keeps workspaces out of it). Beside them the ratio `facts` assumes, and what the device
    held after a full-length prefill against the budget."""
    lines = []
    for _, cells in sorted(groups(docs, ("capacity",)).items(), key=lambda kv: _title(kv[1][0])):
        cells.sort(key=lambda d: (_order(d["request"]["kv"]), _cache(d["request"])))
        base = next((d for d in cells if d["request"]["kv"] == "auto" and _plain(d["request"])), None)
        req = cells[0]["request"]
        budget = req.get("util", 0.9) * (cells[0]["identity"].get("gpu.total_gib") or 0)
        lines.append(f"{_title(cells[0])}, budget {budget:.2f} GiB, context "
                     f"{req['max_model_len']:,}, {req['engine'].get('max_num_seqs', 256)} seqs")
        lines.append(f"  {'kv':30} {'backend':22} {'KV tokens':>10} {'x auto':>7} {'/GiB':>6} "
                     f"{'assumed':>8} {'KV GiB':>7} {'held GiB':>9} {'over':>6}")

        def tokens(d):
            res = d["resolved"]
            return res.get("kv_tokens") or (res.get("num_gpu_blocks") or 0) * res["block_size"]

        for d in cells:
            kv, res, r = d["request"]["kv"], d["resolved"], d["result"]
            ratio = dense = assumed = ""
            if base is not None and tokens(base):
                ratio = f"{tokens(d) / tokens(base):7.2f}"
                if res.get("kv_gib") and base["resolved"].get("kv_gib"):
                    dense = (f"{tokens(d) / res['kv_gib'] / (tokens(base) / base['resolved']['kv_gib']):6.2f}")
            if kv in F.KV_DTYPE_BYTES:
                assumed = f"{F.KV_DTYPE_BYTES['auto'] / F.KV_DTYPE_BYTES[kv]:8.2f}"
            held = r["device_used_gib"]
            lines.append(f"  {_cache(d['request']):30} {res.get('backend', '?'):22} {tokens(d):10,} {ratio:>7} {dense:>6} "
                         f"{assumed:>8} {res.get('kv_gib', float('nan')):7.2f} {held:9.2f} "
                         f"{held - budget:+6.2f}")
        lines.append("")
    return lines


def speed(docs: list[dict]) -> list[str]:
    """Decode time a step by depth, one sequence, as a factor of fp8's (what
    `facts.kv_decode_time` prices); prefill throughput as a factor of auto's; and the
    batched decode rate where the cache held the batch."""
    lines = []
    for _, cells in sorted(groups(docs, ("speed",)).items(), key=lambda kv: _title(kv[1][0])):
        cells.sort(key=lambda d: (_order(d["request"]["kv"]), _cache(d["request"])))
        # By the cache a row is -- format and variant -- so fp8 with its sliding layers native
        # is a row beside fp8; the references are the plain ones.
        rows = {_cache(d["request"]): {(r["depth"], r["batch"]): r for r in d["result"]["rows"]}
                for d in cells}
        depths = sorted({dep for d in cells for dep in d["request"]["depths"]})
        batches = sorted({b for d in cells for b in d["request"].get("batches", [1])})
        lines.append(_title(cells[0]))
        head = "".join(f"{f'{x // 1024}K':>14}" for x in depths)
        for what, batch, key, ref, unit in (
                ("decode ms/step (x fp8)", 1, "decode_ms_per_step", "fp8", "{:.1f}"),
                ("prefill tok/s (x auto)", 1, "prefill_tok_s", "auto", "{:.0f}"),
                *((f"decode tok/s, {b} seqs (x auto)", b, "decode_tok_s", "auto", "{:.0f}")
                  for b in batches if b != 1)):
            lines.append(f"  {what:44}{head}")
            for kv, by in rows.items():
                cols = []
                for dep in depths:
                    r, b = by.get((dep, batch)), rows.get(ref, {}).get((dep, batch))
                    if not r or key not in r:
                        cols.append(f"{'-':>14}")
                        continue
                    f = f" ({r[key] / b[key]:.2f})" if b and key in b and kv != ref else ""
                    cols.append(f"{unit.format(r[key]) + f:>14}")
                assumed = (f"   assumed {F.kv_decode_time(kv) / F.kv_decode_time('fp8'):.2f}"
                           if key == "decode_ms_per_step" and kv in F.KV_DTYPE_BYTES else "")
                lines.append(f"  {kv:44}{''.join(cols)}{assumed}")
        lines.append("")
    return lines


def kld_against(ref: dict, got: dict) -> dict:
    """A format's next-token distributions against 16-bit's, at the same positions of the same
    text (`runner.kld`): mean KL(16-bit || format) a position, its NLL on the text less 16-bit's,
    and how often the top token is the same -- each a mean over windows, with the windows'
    standard error. KL is over 16-bit's top k and one tail bucket for the rest; a token of
    16-bit's top k outside the format's is given the format's least kept logprob, which
    overstates q there and understates KL a little, alike for every format."""
    import numpy as np
    p_ids, p_lp = ref["ids"], ref["logprobs"].astype(np.float64)
    q_ids, q_lp = got["ids"], got["logprobs"].astype(np.float64)
    match = p_ids[..., :, None] == q_ids[..., None, :]
    q_at_p = np.where(match, q_lp[..., None, :], -np.inf).max(-1)
    floor = np.where(np.isfinite(q_lp), q_lp, np.inf).min(-1, keepdims=True)
    q_at_p = np.where(np.isfinite(q_at_p), q_at_p, floor)
    pp, qq = np.exp(p_lp), np.exp(q_at_p)
    p_tail = np.clip(1 - pp.sum(-1), 1e-9, 1)
    q_tail = np.clip(1 - qq.sum(-1), 1e-9, 1)
    kl = (pp * (p_lp - q_at_p)).sum(-1) + p_tail * (np.log(p_tail) - np.log(q_tail))
    dnll = ref["actual"].astype(np.float64) - got["actual"].astype(np.float64)
    top1 = (p_ids[..., 0] == q_ids[..., 0]).astype(np.float64)

    def mean_se(x):
        per = x.mean(-1)
        return float(per.mean()), float(per.std(ddof=1) / np.sqrt(len(per))) if len(per) > 1 else 0.0
    return {"kl": mean_se(kl), "dnll": mean_se(dnll), "top1": mean_se(top1)}


def kld(docs: list[dict]) -> list[str]:
    """KL divergence from 16-bit, by format, smallest first: what orders formats too close to
    16-bit for task scores to tell apart."""
    import numpy as np
    lines = []
    for _, cells in sorted(groups(docs, ("kld",)).items(), key=lambda kv: _title(kv[1][0])):
        base = next((d for d in cells if d["request"]["kv"] == "auto" and _plain(d["request"])), None)
        lines.append(_title(cells[0]))
        if base is None:
            lines += ["  (no 16-bit cell in this setting: nothing to compare against)", ""]
            continue
        if not all((Path(d["_dir"]) / d["result"]["sidecar"]).exists() for d in cells):
            # The logprobs are kept beside a run's cells, not in the repository's copy of them.
            lines += ["  (logprobs not beside these cells: `run kld` writes them)", ""]
            continue

        def side(d):
            with np.load(Path(d["_dir"]) / d["result"]["sidecar"]) as z:
                return {k: z[k] for k in z.files}
        ref = side(base)
        rows = []
        for d in cells:
            if d is base:
                continue
            m = kld_against(ref, side(d))
            rows.append((m["kl"][0], _cache(d["request"]), m))
        lines.append(f"  {'kv':36} {'KL x1e-3':>16} {'dNLL x1e-3':>16} {'top-1 same':>14}")
        for _, name, m in sorted(rows, key=lambda r: r[0]):
            kl, dn, t1 = m["kl"], m["dnll"], m["top1"]
            lines.append(f"  {name:36} {kl[0] * 1e3:8.2f} +-{kl[1] * 1e3:5.2f} "
                         f"{dn[0] * 1e3:+8.2f} +-{dn[1] * 1e3:5.2f} {t1[0]:9.2%} +-{t1[1]:.2%}")
        lines.append("")
    return lines


def failures(docs: list[dict]) -> list[str]:
    bad = [d for d in docs if "error" in d]
    if not bad:
        return []
    return ["Failed cells", *(f"  {d['_file']}: {d['error']}" for d in bad), ""]


def stacks(docs: list[dict]) -> list[str]:
    """One stack name with two identities is a stack that changed mid-sweep."""
    seen: dict[str, set] = defaultdict(set)
    ids: dict[str, set] = defaultdict(set)
    for d in docs:
        if d.get("identity"):
            seen[d["_file"].split("__")[0]].add(stack_label(d))
            ids[d["_file"].split("__")[0]].add(stack_id(d))
    out = []
    for name, labels in sorted(seen.items()):
        out.append(f"stack {name}: " + "; ".join(sorted(labels)))
        if len(ids[name]) > 1:   # by identity: a field ignored joins what its label still shows
            out.append(f"  !! {name} ran as {len(ids[name])} different stacks: they do not pair")
    return out + [""]


def report(directory: Path, ignore: tuple[str, ...] = ()) -> str:
    global IGNORED
    IGNORED = tuple(ignore)
    docs = load(directory)
    sections = (stacks(docs), quality(docs), kld(docs), capacity(docs), speed(docs),
                failures(docs))
    return "\n".join(line for s in sections for line in s).rstrip() + "\n"
