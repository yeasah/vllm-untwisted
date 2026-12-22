"""A client of the API, not a second way in.

The rule from `docs/design.md`: the manager has no internal path that bypasses its own
API. This used to break it -- every command reached into the store directly -- which is
how a UI ends up with privileged access a CLI can never catch up to.

So every command here is an HTTP call. With `--url` it talks to a running manager;
without one it starts a server on a loopback port for the length of the command and
talks to that. Same handlers, same wire format, no requirement that a manager already be
running just to import a shell script -- and no second code path that would have to be
kept honest as the API grows.

This also stays deliberately small. It is not a mirror of every endpoint -- mirroring a
UI's command surface is what makes two surfaces a permanent tax -- it is the handful of
things done constantly, plus `api` for everything else.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import math
from urllib.parse import quote
import contextlib
import json
import os
import signal
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

DEFAULT_STORE = Path(
    os.environ.get("UNTWISTED_STORE")
    or Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    / "vllm-untwisted" / "configs.db"
)
DEFAULT_URL = os.environ.get("UNTWISTED_URL")
#: A managing key, for a manager at `--url` (`untwisted key add NAME --manage --user U`).
DEFAULT_KEY = os.environ.get("UNTWISTED_KEY")
STATUS_MARK = {"known-good": "ok", "regressed": "!!", "draft": "--"}


@contextlib.asynccontextmanager
async def connect(args: argparse.Namespace) -> AsyncIterator[httpx.AsyncClient]:
    if args.url:
        headers = {"Authorization": f"Bearer {args.key}"} if args.key else {}
        async with httpx.AsyncClient(base_url=args.url, timeout=30.0,
                                     headers=headers) as client:
            yield client
        return
    # No server given: run one here for the length of the command. Not an in-process
    # shortcut -- httpx's ASGI transport buffers whole responses, so the event stream
    # would hang, and half an API is worse than a server that costs 200ms to start.
    from vllm_untwisted.api import create_app
    from vllm_untwisted.api.serve import running_server
    from vllm_untwisted.store import Store

    from vllm_untwisted import auth
    store = Store(args.store)
    try:
        # Let in by a token of its own, made for this command and never written down:
        # whoever can open the store can do anything the API can, and nobody else.
        app = create_app(store)
        app.state.local_token = auth.token()
        async with running_server(app) as url:
            async with httpx.AsyncClient(
                    base_url=url, timeout=30.0,
                    headers={"Authorization": f"Bearer {app.state.local_token}"}) as client:
                yield client
    finally:
        store.close()


def _fail(response: httpx.Response) -> int:
    detail = response.json().get("detail", response.text) if response.content else response.text
    print(f"error: {detail}", file=sys.stderr)
    return 1


async def cmd_add(client: httpx.AsyncClient, args) -> int:
    path = Path(args.file)
    # Read here, parse there, as for import-sh.
    r = await client.post("/api/configs/import-yaml",
                          json={"name": args.name or path.stem, "content": path.read_text(),
                                "description": args.description})
    if r.status_code >= 400:
        return _fail(r)
    print(f"added  {r.json()['name']}")
    return 0


async def cmd_slot(client: httpx.AsyncClient, args) -> int:
    if args.action == "add":
        r = await client.post("/api/slots", json={
            "name": args.name, "gpus": [int(g) for g in args.gpus.split(",")],
            "vram_gib": args.vram, "description": args.description})
    elif args.action == "rm":
        r = await client.delete(f"/api/slots/{args.name}")
    else:
        r = await client.get("/api/slots")
        if r.status_code < 400:
            for s in r.json():
                gpus = ",".join(map(str, s["gpus"]))
                print(f"{s['name']:<20} gpus {gpus:<6} {s['vram_gib']:>6.1f} GiB each  {s['id']}")
            return 0
    if r.status_code >= 400:
        return _fail(r)
    if r.content:
        print(f"{args.action:<6} {r.json()['name']}")
    return 0


def _password(args) -> str | None:
    """A password from stdin when asked (`--password-stdin`, for scripts), else typed twice
    at a prompt that does not echo it."""
    import getpass
    if args.password_stdin:
        return sys.stdin.readline().rstrip("\n")
    first = getpass.getpass("password: ")
    if first != getpass.getpass("again: "):
        print("error: the two did not match", file=sys.stderr)
        return None
    return first


async def cmd_user(client: httpx.AsyncClient, args) -> int:
    """Accounts for the management interface. The first is made here: there is no one yet
    to log in and make it."""
    if args.action in ("add", "passwd"):
        password = _password(args)
        if password is None:
            return 1
        r = (await client.post("/api/users", json={"name": args.name, "password": password})
             if args.action == "add" else
             await client.patch(f"/api/users/{args.name}", json={"password": password}))
    elif args.action == "rm":
        r = await client.delete(f"/api/users/{args.name}")
    else:
        r = await client.get("/api/users")
        if r.status_code < 400:
            for u in r.json():
                print(f"{u['name']:<24} last login {u['last_login_at'] or 'never'}")
            return 0
    if r.status_code >= 400:
        return _fail(r)
    print(f"{args.action:<6} {args.name}")
    return 0


async def cmd_key(client: httpx.AsyncClient, args) -> int:
    """API keys: for the router, or with --manage, for this CLI against a manager at --url
    on an account's behalf. A key is printed once, when made or reset."""
    if args.action == "add":
        r = await client.post("/api/keys", json={
            "name": args.name, "scope": "manage" if args.manage else "serve",
            "user": args.user, "models": args.model or None, "extras": args.extra or []})
    elif args.action == "reset":
        r = await client.post(f"/api/keys/{args.name}/reset")
    elif args.action in ("enable", "disable"):
        r = await client.patch(f"/api/keys/{args.name}", json={"enabled": args.action == "enable"})
    elif args.action == "rm":
        r = await client.delete(f"/api/keys/{args.name}")
    else:
        r = await client.get("/api/keys")
        if r.status_code < 400:
            for k in r.json():
                models = ("every model" if k["models"] is None
                          else ", ".join(m["handle"] or m["id"] for m in k["models"]))
                print(f"{k['id']}  {k['shown']:<12} {k['scope']:<7} "
                      f"{'on ' if k['enabled'] else 'off'} {k['name']:<20} "
                      f"{k['user'] or models}{' +' + ','.join(k['extras']) if k['extras'] else ''}")
            return 0
    if r.status_code >= 400:
        return _fail(r)
    doc = r.json() if r.content else {}
    if doc.get("secret"):
        print(f"{doc['id']}  {doc['name']}")
        print(doc["secret"])
        print("(shown this once: keep it now)", file=sys.stderr)
    else:
        print(f"{args.action:<7} {args.name}")
    return 0


def _requirements(args) -> dict | None:
    """The requirements the flags state, or None if they state none."""
    if args.quant is None:
        return None
    return {
        "quant": args.quant, "revision": args.revision,
        "at_least": {"context": args.context, "sequences": args.concurrency,
                     "kv_reserve": args.kv_reserve if args.kv_reserve is not None else 1.0},
        "at_most": {"slowdown": args.max_slowdown / 100},
        "exclude": {"kv_cache_dtype": args.exclude_kv} if args.exclude_kv else {},
        "prefer": [p for p in (args.prefer or "kv_precision").split(",") if p],
        "features": {"tools": args.tools, "reasoning": args.reasoning,
                     "vision": args.vision, "max_pixels": args.max_pixels},
        "offload": {"gib": args.offload_gib,
                    "families": [f for f in (args.offload or "").split(",") if f]}}


async def cmd_intent(client: httpx.AsyncClient, args) -> int:
    if args.action == "add":
        r = await client.post("/api/intents", json={
            "name": args.name, "handle": args.handle, "configuration": args.config,
            "description": args.description,
            "idle_release_minutes": args.idle_release, "model": args.model,
            "modes": [dict(zip(("mode", "as"), m.split("=", 1))) for m in args.mode],
            "requirements": _requirements(args)})
    elif args.action == "handle":
        r = await client.patch(f"/api/intents/{args.name}", json={
            "handle": args.handle, "keep_old": "alias" if args.alias else "retired"})
    elif args.action == "rm":
        r = await client.delete(f"/api/intents/{args.name}")
    else:
        r = await client.get("/api/intents")
        if r.status_code < 400:
            for i in r.json():
                runs = ", ".join(
                    f"{r['configuration']} in {r['slot']}" if r["fitted"]
                    else f"{r['configuration']} (by hand)" for r in i.get("runs") or []
                ) or ("(not fitted)" if i.get("requirements") else "(nothing to run)")
                print(f"{i['handle']:<24} {i['name']:<36} -> {runs}")
                if req := i.get("requirements"):
                    least, f = req["at_least"], req["features"]
                    wants = [o for o in ("tools", "reasoning", "vision") if f[o]]
                    print(f"  needs {req['quant']}@{req['revision']}, at least "
                          f"{least['context']:,} context x{least['sequences']} (KV "
                          f"{least['kv_reserve']:g}x)" + (f", {', '.join(wants)}" if wants
                                                         else ""))
                    excluded = [v for vs in req["exclude"].values() for v in vs]
                    print(f"  at most {req['at_most']['slowdown']:.0%} slower; prefer "
                          f"{' > '.join(req['prefer']) or 'nothing'}"
                          + (f"; never {', '.join(excluded)}" if excluded else ""))
                for m in i["modes"]:
                    only = "  (chat completions only)" if m.get("endpoints") else ""
                    print(f"  {i['handle']}:{m['as']:<{22 - len(i['handle'])}} "
                          f"mode {m['mode']}{only}")
            return 0
    if r.status_code >= 400:
        return _fail(r)
    if r.content:
        body = r.json()
        print(f"{args.action:<6} {body['name']}  (clients send model={body['handle']!r})")
    return 0


async def cmd_catalogue(client: httpx.AsyncClient, args) -> int:
    r = await client.get("/api/catalogue")
    if r.status_code >= 400:
        return _fail(r)
    for model in r.json():
        if args.model and args.model.lower() not in model["name"].lower():
            continue
        e = model["entries"]
        print(f"{model['name']}  [{model['id']}]")
        print(f"  quants     {', '.join(q['name'] for q in e['quant']) or '-'}")
        print(f"  loras      {', '.join(q['name'] for q in e['lora']) or '-'}")
        print(f"  templates  {', '.join(q['name'] for q in e['chat_template']) or '-'}")
        for mode in e["mode"]:
            if mode.get("implicit"):
                continue  # the items themselves are listed above
            parts = [f"{k}={mode[k]}" for k in ("default_reasoning",) if mode.get(k)]
            if mode.get("chat_template"):
                parts.append("(chat completions only)")
            print(f"  mode       {mode['name']}  {' '.join(parts)}")
        alone = [m["name"] + (" (chat completions only)" if m.get("chat_template") else "")
                 for m in e["mode"] if m.get("implicit")]
        print(f"  on its own {', '.join(alone) or '-'}")
    return 0


#: KV types in a column's width.
KV_SHORT = {"turboquant_4bit_nc": "tq4", "nvfp4": "nvfp4", "fp8": "fp8", "auto": "16-bit"}


async def cmd_practical(client: httpx.AsyncClient, args) -> int:
    """The smallest card each catalogue model is practical on, worked out (`practical.py`),
    beside what the catalogue says: a draft to judge the catalogue's `min_vram` by."""
    r = await client.get("/api/catalogue/practical", params={
        "bits_small": args.bits_small, "bits": args.bits, "bits_large": args.bits_large,
        "max_slowdown": args.max_slowdown, "context": args.context, "derate": args.derate,
        "min_kv": args.min_kv})
    if r.status_code >= 400:
        return _fail(r)
    doc = r.json()
    p = doc["params"]
    print(f"text only, {p['context'] // 1024}K context, KV no smaller than {p['min_kv']}; "
          f"{p['bits_small']:g} bpw "
          f"under {p['small_b'] / 1e9:g}B parameters, {p['bits']:g} between, {p['bits_large']:g} "
          f"from {p['large_b'] / 1e9:g}B; experts offloaded at most {p['max_slowdown']:.0%} "
          f"slower" + (f"; the link derated {p['derate']:.0%}" if p["derate"] else ""))
    print(f"{'model':32} {'now':>4} {'card':>4} {'needs':>6}  {'size':12} {'kv':6} {'from':22} basis")
    for m in doc["models"]:
        size = f"{m['size']} {m['params_b']:g}B" if m["size"] else ""
        need = f"{m['needs_gib']:.1f}" if m["needs_gib"] is not None else "--"
        flag = " <<" if m["card"] and m["current"] and m["card"] != m["current"] else ""
        print(f"{m['model']:32} {m['current'] or '--':>4} {m['card'] or '--':>4} {need:>6}  "
              f"{size:12} {KV_SHORT.get(m['kv'], m['kv'] or ''):6} {(m['revision'] or '')[:22]:22} "
              f"{m['basis']}{flag}")
    return 0


async def cmd_render(client: httpx.AsyncClient, args) -> int:
    if args.save:
        r = await client.post(f"/api/intents/{args.intent}/render", json={
            "slot": args.slot, "name": args.save, "link": args.link, "force": args.force},
            timeout=180.0)
        if r.status_code >= 400:
            return _fail(r)
        body = r.json()
        print(f"saved {body['configuration']['name']}"
              + ("  (linked: the intent runs it)" if body["linked"] else ""))
        print(body["candidate"]["rendered"], end="")
        return 0
    r = await client.get(f"/api/intents/{args.intent}/render",
                         params={"slot": args.slot} if args.slot else None, timeout=180.0)
    if r.status_code >= 400:
        return _fail(r)
    for slot in r.json():
        if slot["unrenderable"]:
            print(f"{slot['slot']}: nothing renders -- {slot['unrenderable']}")
            continue
        for i, c in enumerate(slot["candidates"]):
            e = c["estimate_gib"]
            mark = "fits" if c["fits"] else "over"
            print(f"{slot['slot']} #{i}: {mark} by estimate -- needs ~{e['needed']} of "
                  f"{e['budget']} GiB (weights {e['weights']}, KV {e['kv']}, overhead "
                  f"{e['overhead']}" + (f", {e['offloaded']} offloaded" if e["offloaded"]
                                        else "") + ")")
            for note in c["notes"]:
                print(f"    {note}")
            if args.verbose or (i == 0 and c["fits"]):
                for line in c["rendered"].splitlines():
                    print(f"    | {line}")
    return 0


async def cmd_fit(client: httpx.AsyncClient, args) -> int:
    """Fit an intent: start its candidates in each slot until one holds (tier 2), and print
    what happens as it happens. Minutes, not seconds -- each candidate is an engine start.

    Interrupting cancels the fit, and the trial it has running; what it already found for
    a slot is kept.
    """
    if args.show:
        return await _show_fits(client, args.intent)
    # Progress over minutes: a line as it happens, even into a file or a pipe.
    with contextlib.suppress(AttributeError, ValueError):
        sys.stdout.reconfigure(line_buffering=True)
    interrupted = asyncio.Event()
    loop = asyncio.get_running_loop()
    installed = []
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, interrupted.set)
            installed.append(sig)
    watcher = asyncio.create_task(_watch_fit(client, args))
    waiter = asyncio.create_task(interrupted.wait())
    try:
        done, _ = await asyncio.wait({watcher, waiter}, return_when=asyncio.FIRST_COMPLETED)
        if watcher in done:
            return watcher.result()
        with contextlib.suppress(OSError):
            print("cancelling the fit", file=sys.stderr)
        with contextlib.suppress(Exception):
            await client.post("/api/fit/cancel", timeout=120.0)
        # The stream carries the cancelled fit's last word, but not if it went first.
        with contextlib.suppress(Exception):
            return await asyncio.wait_for(watcher, timeout=5.0)
        return 130
    finally:
        for task in (watcher, waiter):
            task.cancel()
        for sig in installed:
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.remove_signal_handler(sig)


async def _watch_fit(client: httpx.AsyncClient, args) -> int:
    """Start the fit and follow it. Subscribed first: the fit publishes its first trial
    the moment it is accepted, and a stream opened after the answer would miss it."""
    async with client.stream("GET", "/api/events", timeout=None) as stream:
        lines = stream.aiter_lines()
        async for line in lines:
            if line.startswith(": connected"):
                break
        r = await client.post(f"/api/intents/{args.intent}/fit", timeout=180.0,
                              json={"slot": args.slot, "limit": args.limit,
                                    "survey": args.survey})
        if r.status_code >= 400:
            return _fail(r)
        started = r.json()
        intent_id = started["intent"]
        print(f"fitting {started['name']}")
        event = None
        async for line in lines:
            if line.startswith("event: "):
                event = line.removeprefix("event: ").strip()
                continue
            if not line.startswith("data: ") or not (event or "").startswith("fit."):
                continue
            data = json.loads(line.removeprefix("data: "))
            if data.get("intent") != intent_id:
                continue
            if event == "fit.planning":
                print(f"  {data['detail']}")
                continue
            if event == "fit.planned":
                print(f"to {', '.join(data['slots']) or 'no slot'}")
                continue
            if event == "fit.attempt":
                head = (f"{data['slot']} trim: KV {data['kv_cache_dtype']}, "
                        f"{data['offload_gib']:g} GiB of host RAM allowed" if data.get("trim")
                        else f"{data['slot']} #{data['n']}/{data['of']} "
                        + (f"{data['quant']} " if data.get("quant") else "") + "KV "
                        f"{data['kv_cache_dtype']}" + (f", {data['offload_gib']:g} GiB offloaded"
                                                       if data["offload_gib"] else ""))
                if data["outcome"] == "starting":
                    print(f"{head}: starting")
                    continue
                if data["outcome"] == "downloading":
                    print(f"{head}: {data['detail']}")
                    continue
                took = (f" in {data['startup_seconds']:.0f}s"
                        if data.get("startup_seconds") else "")
                print(f"{head}: {data['outcome']}{took} -- {data['detail']}")
                decode = data.get("decode")
                if decode:
                    print(f"    decode: {decode['warm_ms']:.1f} ms a token warm "
                          f"({decode['first_ms']:.1f} over the first half)"
                          + (f", {decode['hit_pct']:.0f}% of routed experts from VRAM"
                             if decode.get("hit_pct") is not None else "")
                          + (f"; resident ~{data['resident_ms']:.1f} ms, so ~"
                             f"{data['slowdown']:.0%} slower" if data.get("slowdown")
                             is not None else ""))
                experts = data.get("experts")
                if experts:
                    print(f"    experts: VRAM {experts.get('experts_vram_pct')}%, host "
                          f"{experts.get('experts_host_pct')}%, disk "
                          f"{experts.get('experts_disk_pct')}%"
                          + (f"; {experts['experts_idle_gib']} GiB pinned and idle"
                             if float(experts.get("experts_idle_gib") or 0) else ""))
            elif event == "fit.points":
                _print_points(data["points"])
            elif event == "fit.slot":
                if data["outcome"] == "fits":
                    print(f"{data['slot']}: kept {data['config']}"
                          + (f"  (but the intent runs {data['overridden_by']!r}, linked by "
                             f"hand, until that is cleared)" if data.get("overridden_by")
                             else ""))
                else:
                    print(f"{data['slot']}: {data['outcome']}"
                          + (f" -- {data['detail']}" if data.get("detail") else ""))
                for c in data.get("compromises") or []:
                    print(f"    would fit with {c['detail']}")
            elif event == "fit.done":
                if data.get("error"):
                    print(f"fit failed: {data['error']}", file=sys.stderr)
                    return 1
                if data.get("cancelled"):
                    print("cancelled", file=sys.stderr)
                    return 130
                return 0 if data.get("fitted") else 1
    return 1


def _print_points(points: list[dict]) -> None:
    """Every point a fit considered, by quant if a rule chose among several, and KV dtype:
    what each context would give."""
    for quant, dtype in dict.fromkeys((p.get("quant"), p["kv_cache_dtype"]) for p in points):
        row = [p for p in points if (p.get("quant"), p["kv_cache_dtype"]) == (quant, dtype)]
        if all(not p["context"] for p in row):     # a quant whose weights leave no room
            print(f"    {quant}: {row[0]['why']}")
            continue
        cells = []
        for p in row:
            what = (f"~{p['slowdown']:.0%}" if p["slowdown"] is not None
                    else f"{p['kv_tokens']:,} tok" if p["kv_tokens"] else "ok")
            mark = "" if p["feasible"] else " x"
            cells.append(f"{p['context'] // 1024}K {what}{mark}"
                         + ("*" if p["measured"] else ""))
        print(f"    {(quant + ' ') if quant else ''}{dtype:<20} " + "  ".join(cells))


async def _show_fits(client: httpx.AsyncClient, intent: str) -> int:
    r = await client.get(f"/api/intents/{intent}/fits")
    if r.status_code >= 400:
        return _fail(r)
    fits = r.json()
    if not fits:
        print(f"{intent} has not been fitted")
    for f in fits:
        m = f["measured"]
        head = f"{f['slot']}: " + (f"{f['config']} (tier {f['tier']}, {f['fitted_at']})"
                                   if f["config"] else f"nothing fits ({f['fitted_at']})")
        print(head)
        if m:
            print(f"    KV {m['kv_cache_dtype']}: {m['detail']}"
                  + (f"; compile {m['compile_state']}" if m.get("compile_state") else ""))
            if m.get("slowdown") is not None:
                print(f"    decode ~{m['slowdown']:.0%} slower than resident, estimated "
                      f"({m['decode']['warm_ms']:.1f} ms a token measured)")
        for why in f["stale"]:
            print(f"    stale: {why}")
        for why in f.get("improvable") or []:
            print(f"    a refit might do better: {why}")
        if not m:
            for a in f["attempts"]:
                print(f"    #{a['n']} {a['kv_cache_dtype']}: {a['outcome']} -- {a['detail']}")
            for c in f.get("compromises") or []:
                print(f"    would fit with {c['detail']}")
    return 0


#: What the image sweep reads of each start, from its engine's facts.
IMAGE_COST_FACTS = ("kv_extended_gib", "kv_cache_size_tokens", "consumed_memory_gib",
                    "peak_activation_gib", "warmup_free_gib", "attention_backend",
                    "experts_vram_gib")


async def cmd_image_cost(client: httpx.AsyncClient, args) -> int:
    """What taking images costs, one model per image processor in use: a kept configuration
    started twice on its slot -- text only, then with images as the appliance serves them
    (`inputs.py`: held to about 1 MP, video and audio off, a small processor cache) -- and the
    KV cache each got. The difference, less the vision tower's weights, is what the profiler
    reserves for an image: what the plugin's chunked MLP transients should keep near nothing."""
    from vllm_untwisted import inputs
    plans: dict[str, dict] = {}
    for intent in (await client.get("/api/intents")).json():
        if not intent.get("model"):
            continue
        for f in (await client.get(f"/api/intents/{intent['id']}/fits")).json():
            if not f.get("config_id") or (args.slot and f["slot"] != args.slot):
                continue
            got_config = (await client.get(f"/api/configs/{f['config_id']}")).json()
            config = {"name": got_config["name"], **got_config["doc"]}
            opts = config["options"]
            repo, rev = opts.get("model"), str(opts.get("revision") or "main")
            got = await client.get("/api/facts", params={"repo": repo, "revision": rev})
            if got.status_code != 200:
                continue
            summary = got.json()["summary"]
            processor = summary.get("processor") or {}
            if not (processor.get("image") or {}).get("image_processor_type"):
                base = await client.get("/api/facts", params={"repo": intent["model"],
                                                              "revision": "main"})
                processor = (base.json()["summary"].get("processor") or {}) \
                    if base.status_code == 200 else {}
            kind = (processor.get("image") or {}).get("image_processor_type")
            if not kind or not summary.get("vision_gib") or (args.only and kind not in args.only):
                continue
            plan = {"kind": kind, "config": config, "slot": args.slot or f["slot"],
                    "processor": processor, "vision_gib": summary["vision_gib"],
                    "size": summary.get("vram_gib") or 0}
            if kind not in plans or plan["size"] < plans[kind]["size"]:
                plans[kind] = plan
    if not plans:
        print("no kept configuration of a model that takes images")
        return 1
    for plan in plans.values():
        print(f"{plan['kind']}: {plan['config']['name']} on {plan['slot']}")
    if args.dry_run:
        return 0

    async def measure(plan: dict, opts: dict, label: str) -> dict | None:
        config = plan["config"]
        name = f"image sweep: {config['name']} ({label})"
        # One an interrupted sweep left behind, by its name -- its own, never another's: in
        # the way of this one's, which was refused as a name taken (Hy4-flash, 2026-12-20).
        await client.delete(f"/api/configs/{quote(name, safe='')}")
        made = await client.post("/api/configs", json={
            "name": name, "origin": "derived", "options": opts,
            "env": config.get("env") or {},
            "launcher": config.get("launcher") or ["vllm", "serve"]})
        if made.status_code != 201:
            print(f"  {label}: its configuration was refused: {made.text}")
            return None
        cid = made.json()["id"]
        try:
            started = await client.post("/api/engines", json={"ref": cid, "slot": plan["slot"]})
            if started.status_code != 202:
                print(f"  {label}: not started: {started.text}")
                return None
            eid = started.json()["id"]
            engine = await wait_settled(client, eid, args.timeout)
            facts = engine.get("facts") or {}
            await client.post(f"/api/engines/{eid}/stop")
            # Gone before the next start: a large engine takes a while to let go of its
            # slot, and the next start was refused meanwhile (Hy4-flash, 2026-12-20).
            for _ in range(int(args.timeout / 2)):
                left = await client.get(f"/api/engines/{eid}")
                if left.status_code == 404 or left.json()["state"] in ("stopped", "failed"):
                    break
                await asyncio.sleep(2)
            if engine["state"] != "ready":
                print(f"  {label}: {engine['state']}: {await why_failed(client, cid, eid, engine)}")
                return None
            return {k: facts.get(k) for k in IMAGE_COST_FACTS}
        finally:
            await client.delete(f"/api/configs/{cid}")

    rows = []
    for plan in plans.values():
        base = {k: v for k, v in plan["config"]["options"].items()
                if k not in ("mm_processor_kwargs", "limit_mm_per_prompt", "mm_processor_cache_gb",
                             "language_model_only")}
        text = {**base, "language_model_only": True}
        images = dict(base)
        if limit := inputs.image_limit(plan["processor"]):
            images["mm_processor_kwargs"] = limit
        if off := inputs.others_off(plan["processor"]):
            images["limit_mm_per_prompt"] = off
        images["mm_processor_cache_gb"] = inputs.PROCESSOR_CACHE_GIB
        # And the tower in host RAM, as images on by default would have it: by what it is
        # (`part:vision`), the allowance grown by its weights -- the plugin offloads a tower
        # first, from the same budget as experts.
        hosted = {**images,
                  "cpu_offload_params": sorted(set(images.get("cpu_offload_params") or ())
                                               | {"part:vision"}),
                  "cpu_offload_gb": int(images.get("cpu_offload_gb") or 0)
                  + math.ceil(float(plan["vision_gib"]))}
        print(f"measuring {plan['config']['name']} on {plan['slot']} ...", flush=True)
        a = await measure(plan, text, "text")
        b = await measure(plan, images, "images")
        h = await measure(plan, hosted, "images, tower in host RAM")
        rows.append((plan, a, b, h))
    print()
    def lost(a: dict, b: dict) -> tuple[float, float | None]:
        """KV lost from `a` to `b`, the expert cache's VRAM besides; and that alone."""
        ea, eb = (float(x["experts_vram_gib"]) if x.get("experts_vram_gib") else None
                  for x in (a, b))
        experts = (ea - eb) if ea is not None and eb is not None else None
        return float(a["kv_extended_gib"]) - float(b["kv_extended_gib"]) + (experts or 0.0), experts

    print(f"{'image processor':<30} {'text KV':>8} {'images KV':>9} {'experts':>8} {'cost':>6} "
          f"{'tower':>6} {'beyond':>7} {'hosted':>7}  peak act. text/images")
    for plan, a, b, h in rows:
        if not (a and b and a.get("kv_extended_gib") and b.get("kv_extended_gib")):
            print(f"{plan['kind']:<30} not measured")
            continue
        ka, kb = float(a["kv_extended_gib"]), float(b["kv_extended_gib"])
        # With an expert cache the KV is planned at its reserve, and what images take comes
        # out of the experts' slots in VRAM instead: counted too (Mistral-Small-4 showed
        # its KV unmoved, 2026-12-20).
        cost, experts = lost(a, b)
        tower = float(plan["vision_gib"])
        shown = f"{experts:>8.2f}" if experts is not None else f"{'--':>8}"
        hosted = (f"{lost(a, h)[0]:>7.2f}" if h and h.get("kv_extended_gib") else f"{'--':>7}")
        print(f"{plan['kind']:<30} {ka:>8.2f} {kb:>9.2f} {shown} {cost:>6.2f} {tower:>6.2f} "
              f"{cost - tower:>7.2f} {hosted}  "
              f"{a.get('peak_activation_gib')}/{b.get('peak_activation_gib')}")
    print("GiB, a card's. experts: the expert cache's VRAM lost to images, where there is one; "
          "cost: KV and experts' VRAM lost to images; tower: the vision tower's weights as "
          "stored (a tower offloaded to host RAM costs none of them, a tensor the loader drops "
          "neither); beyond: the rest -- what the profiler reserves for an image; hosted: "
          "the cost with the tower in host RAM (`part:vision`) -- images on by default.")
    return 0


#: What the speculator sweep asks each start for: long enough a reply that the drafter is
#: exercised at every position, the same each time.
SPEC_PROMPT = ("Write a detailed account, of about {words} words, of how a lighthouse keeper "
               "on a remote island prepares for a winter storm, hour by hour.")
#: Concurrent streams each ask their own: the same reply on every stream would route every
#: token through the same experts, and price a batch's expert traffic at one stream's.
SPEC_PROMPTS = (
    SPEC_PROMPT,
    "Write a detailed account, of about {words} words, of how a small bakery gets through "
    "its busiest morning of the year, from before dawn to the last loaf.",
    "Write a detailed account, of about {words} words, of how a river ferry crew handles a "
    "day of spring flooding, crossing by crossing.",
    "Write a detailed account, of about {words} words, of how a mountain hut warden prepares "
    "for a party of climbers caught out by an early snowfall.",
)
#: Words a context fill is made of: plain ones, in an order nothing can predict.
FILL_WORDS = ("harbour field ledger copper window season orchard signal market winter "
              "bridge garden letter engine valley candle meadow pocket thunder lantern "
              "village shadow whistle marble harvest kettle compass ribbon tunnel blanket "
              "granite feather mirror cottage beacon saddle basket chimney ladder pebble "
              "quarry timber velvet anchor barrel canvas furnace glacier hammer island").split()
#: Tokens a fill word comes to, about: a fill is sized by it where the engine cannot count.
FILL_TOKENS_PER_WORD = 1.3
#: vLLM's counters of what the drafter proposed and what was kept, by draft position.
SPEC_ACCEPTED = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
SPEC_VERIFIED = "vllm:spec_decode_num_verified_tokens_per_pos_total"
#: What a speculator run needs past the weights, GiB: a drafter, its KV, the target's KV at
#: the sweep's context, activations, graphs. A rough figure, not a fit.
SPEC_ROOM_GIB = 5.0
#: Of a slot's VRAM, what an engine may count on.
SPEC_USABLE = 0.9
#: The options that say a configuration takes images.
IMAGE_OPTIONS = ("mm_processor_kwargs", "limit_mm_per_prompt", "mm_processor_cache_gb")
#: The plugin's fixed expert cache slot count per layer, for starts compared at one.
EXPERT_SLOTS_ENV = "EXL3_EXPERT_SLOTS"
#: What says a start failed only that something else did: never the cause.
WRAPPERS = ("WorkerProc initialization failed", "Engine core initialization failed",
            "WorkerProc failed to start")


async def wait_settled(client: httpx.AsyncClient, eid: str, timeout: float) -> dict:
    """An engine once it is ready or has ended: a start that fails is dropped by the manager
    at once, and is said as failed, not looked up again."""
    engine: dict = {"state": "starting"}
    for _ in range(int(timeout / 2)):
        got = await client.get(f"/api/engines/{eid}")
        if got.status_code == 404:
            return {**engine, "state": "failed", "gone": True}
        engine = got.json()
        if engine["state"] in ("ready", "failed", "stopped"):
            return engine
        await asyncio.sleep(2)
    return engine


async def why_failed(client: httpx.AsyncClient, cid: str, eid: str, engine: dict) -> str:
    """Why a start failed: as its engine said, else as its run was recorded."""
    if engine.get("failure_summary"):
        return engine["failure_summary"]
    runs = await client.get(f"/api/configs/{cid}/runs")
    for run in runs.json() if runs.status_code == 200 else []:
        if run["id"] == eid:
            return run.get("failure_summary") or run.get("failure_kind") or "failed"
    return engine.get("failure_kind") or "did not become ready"


async def stream_reply(direct: httpx.AsyncClient, served: str, content: str,
                       tokens: int) -> dict:
    """One reply, streamed: when its first token came and its last, and how many -- its
    decode timed apart from its prefill, which at a deep fill is seconds."""
    import time as _time
    began = _time.monotonic()
    first = end = None
    made = prompt = 0
    async with direct.stream("POST", "/v1/chat/completions", json={
            "model": served, "temperature": 0, "max_tokens": tokens, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": content}]}) as reply:
        if reply.status_code != 200:
            return {"error": (await reply.aread()).decode(errors="replace")[:500]}
        async for line in reply.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            # A token of thinking is a token: reasoning streams apart from the answer.
            if any((c.get("delta") or {}).get(k) for c in chunk.get("choices") or ()
                   for k in ("content", "reasoning_content", "reasoning")):
                end = _time.monotonic()
                first = first or end
            if chunk.get("usage"):
                made = chunk["usage"].get("completion_tokens") or made
                prompt = chunk["usage"].get("prompt_tokens") or prompt
    return {"tokens": made, "prompt_tokens": prompt, "began": began,
            "first": first, "end": end}


async def measure_point(direct: httpx.AsyncClient, served: str, streams: int, fill: int,
                        tokens: int) -> dict:
    """One point of a sweep: `streams` replies at once, each its own prompt after `fill`
    tokens of context -- the decode rate of them all, and of what the drafter proposed in
    them, how much was kept at each position (its counters' growth over the point)."""
    before = spec_positions((await direct.get("/metrics")).text)
    filler = fill_text(fill)
    asks = [(f"{filler}\n\n" if filler else "")
            + SPEC_PROMPTS[i % len(SPEC_PROMPTS)].format(words=tokens // 2)
            for i in range(streams)]
    got = await asyncio.gather(*(stream_reply(direct, served, a, tokens) for a in asks))
    after = spec_positions((await direct.get("/metrics")).text)
    point = {"concurrency": streams, "fill": fill}
    if failed := next((g["error"] for g in got if g.get("error")), None):
        return {**point, "error": failed}
    # Each stream's decode, from its first token: summed, what the streams decode at once.
    rates = [(g["tokens"] - 1) / (g["end"] - g["first"]) for g in got
             if g["first"] and g["end"] and g["end"] > g["first"] and g["tokens"] > 1]
    accepted = [a - b for a, b in zip(after[0], before[0] + [0] * len(after[0]))]
    verified = [a - b for a, b in zip(after[1], before[1] + [0] * len(after[1]))]
    drafts = verified[0] if verified else 0
    return {**point, "tokens": sum(g["tokens"] for g in got),
            "prompt_tokens": max(g["prompt_tokens"] for g in got),
            "tokens_per_s": round(sum(rates), 1) if rates else None,
            "per_stream": round(sum(rates) / len(rates), 1) if rates else None,
            "prefill_s": round(max(g["first"] - g["began"] for g in got if g["first"]), 2)
            if any(g["first"] for g in got) else None,
            "accepted": accepted, "verified": verified,
            # Of the drafts, how many kept each position: the rate a longer draft is
            # worth having for.
            "per_position": [round(a / drafts, 3) for a in accepted] if drafts else [],
            "mean_accepted": round(1 + sum(accepted) / drafts, 2) if drafts else None}


def attention_backends(lines: list[str]) -> dict[str, str]:
    """Each attention backend a start chose, and for what: its target's layers, its drafter's,
    a hybrid's linear layers -- not one of them (`LogScanner` keeps the first, which on a
    hybrid is its GDN layers'). From vLLM's table of backends selected."""
    from vllm_untwisted.engine.logscan import ATTENTION_ROW, VISION_MODULES
    out: dict[str, str] = {}
    for line in lines:
        if (m := ATTENTION_ROW.search(line)) and not VISION_MODULES.search(m[2]):
            out.setdefault(m[1], m[2])
    return out


def root_error(lines: list[str]) -> str | None:
    """A failed start's cause as its log says it: the first exception raised that is not
    only another's wrapper, without the process and logger prefix -- a worker's own error,
    not the engine core's report that a worker failed."""
    for i, line in enumerate(lines):
        m = re.search(r"\b(\w+(?:Error|Exception)): (.+)$", line)
        if m and not any(w in m[2] for w in WRAPPERS) and not m[1].startswith("Runtime"):
            if m[1] == "ValidationError":   # pydantic's: what was wrong is the next line
                said = next((n.strip() for n in lines[i + 1:i + 3] if n.strip()), "")
                return f"{m[2].strip()}: {said}"
            return f"{m[1]}: {m[2].strip()}"
    return None


def spec_positions(metrics: str) -> tuple[list[int], list[int]]:
    """Accepted and verified draft tokens by position, from an engine's /metrics text."""
    found: dict[str, dict[int, float]] = {SPEC_ACCEPTED: {}, SPEC_VERIFIED: {}}
    for line in metrics.splitlines():
        for name in found:
            if line.startswith(name + "{"):
                m = re.search(r'position="(\d+)"', line)
                if m:
                    found[name][int(m[1])] = found[name].get(int(m[1]), 0) + float(line.split()[-1])
    n = max([*found[SPEC_ACCEPTED], *found[SPEC_VERIFIED], -1]) + 1
    return ([int(found[SPEC_ACCEPTED].get(i, 0)) for i in range(n)],
            [int(found[SPEC_VERIFIED].get(i, 0)) for i in range(n)])


def spec_config(entry: dict, revision: str, max_model_len: int | None = None) -> dict:
    """A catalogue speculator as vLLM's `speculative_config`. One with no model of its own
    -- a draft head inside the checkpoint (MTP, Hy4-flash's DFly) -- is read from the target's
    repo at the target's revision, which vLLM does not take from the target by itself: a repo
    with a branch per bit rate would give it another's (the user, 2026-12-20)."""
    out = {k: v for k, v in entry.items() if v is not None}
    if not out.get("model"):
        out["revision"] = revision
    # A drafter's own context longer than its target's is refused, not capped
    # (Mistral-Small-4's eagle, 64K, under the sweep's 8K).
    if max_model_len and int(out.get("max_model_len") or 0) > max_model_len:
        out["max_model_len"] = max_model_len
    return out


def slot_vram(slot: dict) -> float:
    """A slot's VRAM, all of it, GiB: its budget is a card's, and an engine takes all its
    cards -- or, any of them, one."""
    cards = 1 if slot.get("any_of") else max(len(slot.get("gpus") or ()), 1)
    return (slot.get("vram_gib") or 0) * cards


def fill_text(tokens: int) -> str:
    """About `tokens` of context the reply does not depend on: a drafter is then guessing
    the reply at that depth, and the step attending over all of it."""
    import random
    rng = random.Random(tokens)
    words = [rng.choice(FILL_WORDS) for _ in range(int(tokens / FILL_TOKENS_PER_WORD))]
    lines = (" ".join(words[i:i + 12]) + "." for i in range(0, len(words), 12))
    return "\n".join(lines)


def point_label(label: str, concurrency: int, fill: int) -> str:
    """A speculator's label, with where it was measured, if not at one stream and no fill."""
    return label + (f" c={concurrency}" if concurrency != 1 else "") + (
        f" fill={fill // 1024}K" if fill >= 1024 else f" fill={fill}" if fill else "")


def option_setting(text: str) -> tuple[str, object]:
    """`--set key=value`: an engine option, its value read as JSON where it is (`4`,
    `true`, `{"a": 1}`), else as text; `key=` takes the option away."""
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"{text!r} is not key=value")
    if value == "":
        return key, None
    try:
        return key, json.loads(value)
    except ValueError:
        return key, value


def spec_label(entry: dict) -> str:
    """A catalogue speculator as the sweep names it: its method, and its drafter's repo."""
    return f"{entry.get('method') or 'draft'} {entry.get('model') or '(its own head)'}"


def fit_label(label: str, width: int = 44) -> str:
    """A speculator's label in the table's column: cut in its repo's name, never where it
    was measured -- `k=7 c=4` is what tells a sweep's rows apart."""
    if len(label) <= width:
        return label
    cut = min([i for m in (" k=", " c=", " fill=") if (i := label.find(m)) >= 0]
              or [len(label)])
    head, tail = label[:cut], label[cut:]
    return head[:width - len(tail) - 1] + "…" + tail


def spec_variants(entries: list[dict], lengths: list[int] | None) -> list[tuple[dict, str]]:
    """Each catalogue speculator, labelled -- at each draft length asked for, if any: what a
    longer draft is economical for is a measured speedup, not its acceptance alone (an MoE
    verifies a draft through more of its experts; the user, 2026-12-21)."""
    out = []
    for entry in entries:
        label = spec_label(entry)
        if not lengths:
            out.append((entry, label))
        for k in lengths or ():
            out.append(({**entry, "num_speculative_tokens": k}, f"{label} k={k}"))
    return out


def spec_plan(fits: list[dict]) -> dict:
    """Where to measure a model's speculators, from its kept fits: its smallest weights, on
    the smallest slot that holds them whole with room for a drafter, offload off. A tight fit
    has no room for a drafter's weights and KV (Qwen3.8-27B on one card); with its experts
    offloaded a drafter would take the expert cache's slots, and its speedup count the experts
    it displaced (the user, 2026-12-21). Without such a slot, its smallest kept configuration,
    as it was fitted: `resident` says whether its experts are all in VRAM there."""
    from vllm_untwisted.fit import offloads_experts
    smallest = min(fits, key=lambda f: (f["size"], f["vram"]))
    for f in sorted(fits, key=lambda f: f["vram"]):
        if smallest["size"] and smallest["size"] + SPEC_ROOM_GIB <= f["vram"] * SPEC_USABLE:
            revision = smallest["config"]["options"].get("revision")
            return {**f, "room": True, "resident": True, "revision": (
                revision if revision != f["config"]["options"].get("revision") else None)}
    return {**smallest, "room": False, "resident": not offloads_experts(
        smallest["config"]["options"].get("cpu_offload_params"))}


async def cmd_spec_sweep(client: httpx.AsyncClient, args) -> int:
    """Which catalogue speculators work, and how well: for each model with any, a kept
    configuration started without one and with each, asked for the same few hundred words --
    its generation rate, and of what the drafter proposed, how much was kept at each position.
    One that fails is said with why, and its log kept for review (`--out`)."""
    import json as _json
    import time as _time
    from vllm_untwisted.engine.logscan import LogScanner
    from vllm_untwisted.fit import OFFLOAD_FAMILY
    out_dir = Path(args.out or f"spec-sweep-{_time.strftime('%Y%m%d-%H%M%S')}")
    args.set = dict(getattr(args, "set", None) or ())
    catalogue = {}
    for m in (await client.get("/api/catalogue")).json():
        # Only the speculators asked for, if any were: a model with none of them, not at all.
        if wanted := [e for e in m.get("spec_models") or ()
                      if not args.speculators or any(w in spec_label(e)
                                                     for w in args.speculators)]:
            catalogue[m["name"]] = {**m, "spec_models": wanted}
    slots = {x["name"]: x for x in (await client.get("/api/slots")).json()}
    kept: dict[str, list[dict]] = {}
    for intent in (await client.get("/api/intents")).json():
        model = intent.get("model")
        if model not in catalogue or (args.only and not any(o in model for o in args.only)):
            continue
        for f in (await client.get(f"/api/intents/{intent['id']}/fits")).json():
            if not f.get("config_id") or (args.slot and f["slot"] != args.slot):
                continue
            got = (await client.get(f"/api/configs/{f['config_id']}")).json()
            config = {"name": got["name"], **got["doc"]}
            facts = await client.get("/api/facts", params={
                "repo": config["options"].get("model"),
                "revision": str(config["options"].get("revision") or "main")})
            size = (facts.json()["summary"].get("vram_gib") or 0) if facts.status_code == 200 else 0
            kept.setdefault(model, []).append({
                "config": config, "slot": f["slot"], "size": size,
                "vram": slot_vram(slots.get(f["slot"]) or {})})
    plans = {model: spec_plan(fits) for model, fits in kept.items()}
    for model in sorted(set(catalogue) - set(plans)):
        if not args.only or any(o in model for o in args.only):
            print(f"{model}: no kept configuration -- fit it first")
    if not plans:
        return 1
    for model, plan in plans.items():
        print(f"{model}: {plan['config']['name']} on {plan['slot']}"
              + (f" at {plan['revision']}" if plan.get("revision") else "")
              + f", {len(catalogue[model]['spec_models'])} speculator(s)"
              + ("" if plan["resident"] else
                 " -- its experts stay offloaded: each start at the expert slots of the "
                 "speculator that left fewest"))
    if args.dry_run:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)

    async def run(model: str, plan: dict, label: str, opts: dict,
                  slots: int | None = None) -> dict:
        config = plan["config"]
        name = f"spec sweep: {config['name']} ({label})"
        await client.delete(f"/api/configs/{quote(name, safe='')}")   # one left behind
        row = {"model": model, "speculator": label, "config": opts.get("speculative_config")}
        env = {**(config.get("env") or {}), **({EXPERT_SLOTS_ENV: str(slots)} if slots else {})}
        made = await client.post("/api/configs", json={
            "name": name, "origin": "derived", "options": opts, "env": env,
            "launcher": config.get("launcher") or ["vllm", "serve"]})
        if made.status_code != 201:
            return {**row, "state": "refused", "error": made.text}
        cid = made.json()["id"]
        try:
            started = await client.post("/api/engines", json={"ref": cid, "slot": plan["slot"]})
            if started.status_code != 202:
                return {**row, "state": "not started", "error": started.text}
            eid = started.json()["id"]
            engine = await wait_settled(client, eid, args.timeout)
            log = out_dir / f"{model.replace('/', '__')}__{re.sub(r'[^A-Za-z0-9._-]+', '-', label)}.log"

            async def keep_log() -> list[str]:
                # Every start's, not only a failed one's: what a slow one ran on is in it.
                got = (await client.get(f"/api/engines/{eid}/log", params={"n": 20000}))
                lines = got.json().get("lines", []) if got.status_code == 200 else []
                log.write_text("\n".join(lines))
                row["log"] = str(log)
                return lines

            if engine["state"] != "ready":
                lines = await keep_log()
                row.update(state=engine["state"],
                           error=root_error(lines) or await why_failed(client, cid, eid, engine))
            else:
                got = (await client.get(f"/api/engines/{eid}/log", params={"n": 5000}))
                scan = LogScanner()
                lines = got.json().get("lines", []) if got.status_code == 200 else []
                for line in lines:
                    scan.feed(line)
                if scan.facts.get("expert_slots_per_layer"):
                    row["expert_slots"] = int(scan.facts["expert_slots_per_layer"])
                    row["slots_pinned"] = bool(slots)
                row["attention"] = attention_backends(lines)
                base = f"http://127.0.0.1:{engine['port']}"
                async with httpx.AsyncClient(base_url=base, timeout=args.timeout) as direct:
                    # By the name it serves, as it says: not its run id everywhere -- an
                    # engine started from a configuration serves its model's repo name.
                    listed = (await direct.get("/v1/models")).json().get("data") or [{}]
                    served = listed[0].get("id") or eid
                    points = []
                    for fill in args.fill:
                        for streams in args.concurrency:
                            points.append(await measure_point(direct, served, streams, fill,
                                                              args.tokens))
                await keep_log()
                failed = next((pt["error"] for pt in points if pt.get("error")), None)
                if failed:
                    row.update(state="request failed", error=failed)
                else:
                    row.update(state="ready", points=points)
            await client.post(f"/api/engines/{eid}/stop")
            for _ in range(int(args.timeout / 2)):
                left = await client.get(f"/api/engines/{eid}")
                if left.status_code == 404 or left.json()["state"] in ("stopped", "failed"):
                    break
                await asyncio.sleep(2)
            return row
        finally:
            await client.delete(f"/api/configs/{cid}")

    rows = []
    for model, plan in plans.items():
        base = {k: v for k, v in plan["config"]["options"].items() if k != "speculative_config"}
        if plan.get("revision"):
            base["revision"] = plan["revision"]
        if plan["room"]:
            base.pop("cpu_offload_gb", None)
            base.pop("cpu_offload_params", None)
        if any(base.pop(k, None) is not None for k in IMAGE_OPTIONS):
            # Text is what is measured: no vision tower loaded, nor its encoder profiled --
            # Muse-Glimmer's is gigabytes, in VRAM where its fit kept it.
            base["language_model_only"] = True
            if base.get("cpu_offload_params"):
                base["cpu_offload_params"] = [x for x in base["cpu_offload_params"]
                                              if x not in OFFLOAD_FAMILY["vision"]]
        for key, value in (args.set or {}).items():   # the user's, over the fit's
            if value is None:
                base.pop(key, None)
            else:
                base[key] = value
        # Room for the deepest fill and its reply; else the sweep's own, smaller, context.
        deepest = max(args.fill) + args.tokens + 1024 if max(args.fill) else 0
        base["max_model_len"] = max(min(int(base.get("max_model_len") or args.context),
                                        args.context), deepest)
        if base.get("max_num_seqs") and int(base["max_num_seqs"]) < max(args.concurrency):
            base["max_num_seqs"] = max(args.concurrency)
        revision = str(base.get("revision") or "main")
        print(f"measuring {model} ...", flush=True)

        async def speculate(entry: dict, label: str, slots: int | None = None) -> dict:
            row = await run(model, plan, label,
                            {**base, "speculative_config": spec_config(entry, revision,
                                                                       base["max_model_len"])},
                            slots)
            rates = [pt["tokens_per_s"] for pt in row.get("points") or () if pt.get("tokens_per_s")]
            print(f"  {label}: {row['state']}"
                  + (f", {' / '.join(f'{r:g}' for r in rates)} tok/s" if rates else
                     f" -- {str(row.get('error'))[:200]}")
                  + (f", {row['expert_slots']} expert slots" if row.get("expert_slots") else ""),
                  flush=True)
            return row

        # Its experts cached, a drafter takes slots, and each start is pinned at the fewest
        # any speculator left, so each is measured against the same residency (the user,
        # 2026-12-21). Found by starting each once, at its longest draft -- the most a
        # drafter takes -- before the rest; one that kept more than the fewest runs again.
        variants = spec_variants(catalogue[model]["spec_models"], args.lengths)
        groups: dict[str, list[tuple[dict, str]]] = {}
        for entry, label in variants:
            groups.setdefault(label.rsplit(" k=", 1)[0], []).append((entry, label))
        probes: dict[str, dict] = {}
        pin = None
        if not plan["resident"]:
            print("  each speculator once, at its longest draft, unpinned: the fewest "
                  "expert slots any leaves", flush=True)
            for name, group in groups.items():
                entry, label = max(group, key=lambda v: v[0].get("num_speculative_tokens") or 0)
                probes[label] = await speculate(entry, label)
            took = [r["expert_slots"] for r in probes.values() if r.get("expert_slots")]
            pin = min(took) if took else None
            if pin:
                print(f"  pinned at {pin} expert slots from here", flush=True)
        plain = await run(model, plan, "none", base, pin)
        drafted: list[tuple[dict, str, dict]] = []
        for name, group in groups.items():
            if (failed := [(e, label, r) for e, label in group
                           if (r := probes.get(label)) and r["state"] != "ready"]):
                drafted += failed   # another length of one that did not start fails the same
                continue
            for entry, label in group:
                row = probes.get(label)
                if row is not None and (not pin or (row.get("expert_slots") or 0) <= pin):
                    drafted.append((entry, label, row))
                    continue
                row = await speculate(entry, label, pin)
                drafted.append((entry, label, row))
                if row["state"] != "ready":
                    break
        unaided = {(pt["concurrency"], pt["fill"]): pt for pt in plain.get("points") or ()}
        for row in (plain, *(r for _, _, r in drafted)):
            row["experts_resident"] = plan["resident"]
            if not row.get("points"):
                rows.append(row)
                continue
            for pt in row["points"]:
                out = {**{k: v for k, v in row.items() if k != "points"}, **pt,
                       "speculator": point_label(row["speculator"], pt["concurrency"],
                                                 pt["fill"])}
                ref = unaided.get((pt["concurrency"], pt["fill"])) or {}
                if row is not plain and pt.get("tokens_per_s") and ref.get("tokens_per_s"):
                    out["speedup"] = round(pt["tokens_per_s"] / ref["tokens_per_s"], 2)
                rows.append(out)
        (out_dir / "results.json").write_text(_json.dumps(rows, indent=1))
    print()
    print(f"{'model':<34} {'speculator':<44} {'tok/s':>6} {'x':>5} {'mean':>5}  per position")
    for r in rows:
        if r.get("tokens_per_s") is None:
            print(f"{r['model']:<34} {fit_label(r['speculator']):<44} {r['state']}: {str(r.get('error'))[:80]}")
            continue
        per = " ".join(f"{x:.2f}" for x in r.get("per_position") or [])
        print(f"{r['model']:<34} {fit_label(r['speculator']):<44} {r['tokens_per_s']:>6} "
              f"{r.get('speedup', ''):>5} {r.get('mean_accepted') or '':>5}  {per}"
              + (f"  [{r['expert_slots']} slots{' pinned' if r.get('slots_pinned') else ''}]"
                 if r.get("expert_slots") else "")
              + (f"  {'+'.join(r['attention'])}" if r.get("attention") else ""))
    print(f"\nresults and logs of what failed in {out_dir}/")
    return 0


async def cmd_regress(client: httpx.AsyncClient, args) -> int:
    """The regression suite (`regress.py`): which intents it refits, a run of it, and what
    a run found. A run waits for its refits and prints the report -- hours, for a suite of
    any size; interrupting it cancels the refits still to come. With --detach, against a
    manager given by --url, it is left running there."""
    if args.action == "suite":
        if args.set is not None:
            items = []
            for ref in args.set:
                intent, _, slots = ref.partition(":")
                items.append({"intent": intent, "slots": slots.split(",") if slots else None})
            r = await client.put("/api/regress/suite", json={"items": items})
        else:
            r = await client.get("/api/regress")
        if r.status_code >= 400:
            return _fail(r)
        suite = r.json()["suite"]
        for item in suite:
            print(f"{item['handle']:24} {', '.join(item['slots']) if item['slots'] else 'every slot'}")
        if not suite:
            print("the suite is empty: untwisted regress suite --set HANDLE[:SLOT,SLOT] ...")
        return 0
    if args.action == "run":
        r = await client.post("/api/regress/runs")
        if r.status_code >= 400:
            return _fail(r)
        rid = r.json()["id"]
        print(f"run {rid}: refitting the suite")
        if args.detach:
            return 0
        try:
            while True:
                await asyncio.sleep(10)
                run = (await client.get(f"/api/regress/runs/{rid}")).json()
                if run["state"] not in ("running", "cancelling"):
                    break
        except (KeyboardInterrupt, asyncio.CancelledError):
            await client.post(f"/api/regress/runs/{rid}/cancel")
            print("cancelled")
            return 1
        return _print_run(run)
    # report: the latest run, or the one named
    if args.id:
        r = await client.get(f"/api/regress/runs/{args.id}")
    else:
        r = await client.get("/api/regress")
        if r.status_code < 400:
            runs = r.json()["runs"]
            if not runs:
                print("no runs yet: untwisted regress run")
                return 0
            r = await client.get(f"/api/regress/runs/{runs[0]['id']}")
    if r.status_code >= 400:
        return _fail(r)
    return _print_run(r.json())


def _print_run(run: dict) -> int:
    """A run's report: a line a slot, its findings under it. Non-zero if any regressed."""
    import datetime as _dt
    when = _dt.datetime.fromtimestamp(run["started_at"]).strftime("%Y-%m-%d %H:%M")
    c = run["counts"]
    print(f"run {run['id']} ({when}, {run['state']}): {c['held']} held, {c['changed']} changed, "
          f"{c['regressed']} regressed")
    for item in run["items"]:
        print(f"  {item['verdict'] if 'verdict' in item else '...':10} {item['handle']} @ {item['slot']}")
        for f in item.get("findings") or []:
            print(f"      {'!' if f['level'] == 'bad' else '-'} {f['what']}")
    return 1 if c["regressed"] else 0


async def cmd_revisions(client: httpx.AsyncClient, args) -> int:
    r = await client.get("/api/revisions", params={"model": args.model, "quant": args.quant},
                         timeout=90.0)
    if r.status_code >= 400:
        return _fail(r)
    body = r.json()
    print(f"{body['quant']}  {body['repo']}"
          + (f"  (revisions matching {body['pattern']!r})" if body["pattern"] else ""))
    for rev in body["revisions"]:
        print(f"  {rev['revision']:<28} {'cached' if rev['cached'] else ''}")
    return 0


async def cmd_facts(client: httpx.AsyncClient, args) -> int:
    r = await client.get("/api/facts", params={"repo": args.repo, "revision": args.revision,
                                               "context": args.context,
                                               "refresh": args.refresh}, timeout=180.0)
    if r.status_code >= 400:
        return _fail(r)
    if args.json:
        print(json.dumps(r.json()["facts"], indent=2))
        return 0
    s = r.json()["summary"]
    layers = ", ".join(f"{n} {k}" for k, n in s["layers"].items() if n)
    print(f"{s['repo']}@{s['revision']}  [{s['commit'][:12]}]  {s['architecture']}")
    print(f"  layers     {layers}"
          + (f"; {s['experts']} experts, {s['experts_per_token']} per token"
             if s["experts"] else ""))
    print(f"  weights    {s['vram_gib']} GiB on the GPU serving text, {s['weights_gib']} GiB "
          f"in the files" + (f" at {s['quant']} bpw" if s["quant"] else ""))
    beside = [f"vision tower {s['vision_gib']} GiB" if s["vision_gib"] else None,
              f"token embedding {s['embedding_gib']} GiB, kept in host RAM"
              if s.get("embedding_on_host") and s.get("embedding_gib") else None]
    if any(beside):
        print(f"  beside     {'; '.join(b for b in beside if b)}")
    if s.get("engram_gib"):
        print(f"  engram     {s['engram_gib']} GiB, read from disk a step at a time")
    if p := s.get("params"):
        print(f"  params     {p['total'] / 1e9:.1f}B, {p['active'] / 1e9:.1f}B active"
              + (f", plus {p['engram'] / 1e9:.1f}B of engram" if p.get("engram") else "")
              + "  (as stored: true only of an unquantized checkpoint)")
    kv = s["kv_gib_estimate"]
    print(f"  KV         ~{kv['auto']} GiB, ~{kv['fp8']} GiB as fp8, for {s['kv_context']:,}"
          f" tokens (estimate; a fit measures it)")
    for degree, v in s["tp"].items():
        if degree == "1":
            continue
        verdict = ("ok" if v["usable"] else
                   "text only (language_model_only: the vision tower cannot split)"
                   if v["usable_without_vision"] else
                   f"no ({v.get('blocked', '?')} tensors cannot split)")
        detail = (f", {v['uneven']} uneven (busiest rank {v['busiest']:.2f}x)"
                  if v["uneven"] else "") + (", provisional" if v["provisional"] else "")
        print(f"  TP={degree}       {verdict}{detail}")
    if s["sampling_defaults"]:
        print("  defaults   " + ", ".join(f"{k}={v}" for k, v in s["sampling_defaults"].items()))
    if not s["clean"]:
        print("  survey     NOT CLEAN: tensors the plugin does not recognize")
    return 0


async def cmd_import_sh(client: httpx.AsyncClient, args) -> int:
    total = 0
    for name in args.files:
        path = Path(name).resolve()
        # Read here, parse there: in a container the manager cannot open this file, and
        # parsing stays in one place so nothing can disagree about what a script means.
        r = await client.post("/api/configs/import-sh",
                              json={"filename": str(path), "content": path.read_text(),
                                    "dry_run": args.dry_run})
        if r.status_code >= 400:
            return _fail(r)
        body = r.json()
        for warning in body["warnings"]:
            print(f"warning: {warning}", file=sys.stderr)
        for skipped in body["skipped"]:
            print(f"skip   {skipped} (already present)", file=sys.stderr)
        for added in body["added"]:
            print(f"{'would add' if args.dry_run else 'added   '} {added}")
        total += len(body["added"])
    print(f"{total} configuration(s){' (dry run)' if args.dry_run else ''}",
          file=sys.stderr)
    return 0


async def cmd_ls(client: httpx.AsyncClient, args) -> int:
    entries = (await client.get("/api/configs")).json()
    if not entries:
        print("no configurations", file=sys.stderr)
        return 0
    width = max(len(e["name"]) for e in entries)
    for e in entries:
        runs = f"{e['run_count']} run{'s' if e['run_count'] != 1 else ''}"
        print(f"{STATUS_MARK.get(e['status'], '??')} {e['name']:<{width}}  {e['id']}  {runs}")
    return 0


async def cmd_show(client: httpx.AsyncClient, args) -> int:
    r = await client.get(f"/api/configs/{args.ref}")
    if r.status_code >= 400:
        return _fail(r)
    e = r.json()
    print(f"{e['name']}  [{e['id']}]  {e['status']}")
    if e["description"]:
        print(f"  about    {e['description']}")
    print(f"  origin   {e['origin']}")
    print(f"  created  {e['created_at']}")
    print()
    print(e["rendered"], end="")
    runs = (await client.get(f"/api/configs/{args.ref}/runs",
                             params={"limit": args.runs})).json()
    if runs:
        print(f"\n{len(runs)} most recent run(s):")
        for run in runs:
            detail = run["failure_kind"] or (
                f"{run['startup_seconds']:.1f}s" if run["startup_seconds"] else "")
            compile_state = f"  compile={run['compile_state']}" if run["compile_state"] else ""
            print(f"  {run['started_at']}  {run['outcome']:<7} {detail}{compile_state}")
    return 0


async def cmd_lint(client: httpx.AsyncClient, args) -> int:
    findings = (await client.get("/api/lint")).json()
    if args.ref:
        findings = {k: v for k, v in findings.items() if k == args.ref}
    if not findings:
        print("nothing to report", file=sys.stderr)
        return 0
    warned = 0
    for name, items in findings.items():
        print(name)
        for f in items:
            warned += f["severity"] == "warn"
            print(f"  {f['severity']}  {f['rule']}: {f['message']}")
    return 1 if warned else 0


async def cmd_export(client: httpx.AsyncClient, args) -> int:
    entries = (await client.get("/api/configs")).json()
    if args.ref:
        entries = [e for e in entries if args.ref in (e["name"], e["id"])]
        if not entries:
            print(f"error: no configuration {args.ref!r}", file=sys.stderr)
            return 1
    print(json.dumps([{"name": e["name"], "description": e["description"], "origin": e["origin"],
                       **e["doc"]} for e in entries],
                     indent=2))
    return 0


async def cmd_import_json(client: httpx.AsyncClient, args) -> int:
    for item in json.loads(Path(args.file).read_text()):
        r = await client.post("/api/configs", json=item)
        if r.status_code == 409:
            print(f"skip   {item['name']} (already present)", file=sys.stderr)
        elif r.status_code >= 400:
            return _fail(r)
        else:
            print(f"added  {item['name']}")
    return 0


async def cmd_rename(client: httpx.AsyncClient, args) -> int:
    r = await client.patch(f"/api/configs/{args.ref}", json={"name": args.name})
    return 0 if r.status_code < 400 else _fail(r)


async def cmd_rm(client: httpx.AsyncClient, args) -> int:
    r = await client.delete(f"/api/configs/{args.ref}")
    return 0 if r.status_code < 400 else _fail(r)


async def cmd_api(client: httpx.AsyncClient, args) -> int:
    """Reach any endpoint. What keeps this CLI from having to grow a command per feature."""
    body = json.loads(args.data) if args.data else None
    r = await client.request(args.method, args.path, json=body)
    print(r.text)
    return 0 if r.status_code < 400 else 1


async def cmd_ps(client: httpx.AsyncClient, args) -> int:
    engines = (await client.get("/api/engines")).json()
    if not engines:
        print("no engines running", file=sys.stderr)
    for e in engines:
        started = f"{e['startup_seconds']:.1f}s" if e["startup_seconds"] else "-"
        print(f"{e['id']:<18} {e['intent'] or e['config']:<30} {e['state']:<9} "
              f"{e['slot']:<14} port {e['port'] or '-':<6} started in {started}")
    for reclaimed in (await client.get("/api/box")).json()["reclaimed_orphans"]:
        print(f"reclaimed orphaned engine: {reclaimed}", file=sys.stderr)
    return 0


async def cmd_stop(client: httpx.AsyncClient, args) -> int:
    """Stop one engine by id, or all of them. With neither, the only one -- several
    running is a question this will not guess the answer to."""
    if args.id:
        r = await client.post(f"/api/engines/{args.id}/stop")
        if r.status_code >= 400:
            return _fail(r)
        print(f"stopped {args.id}")
        return 0
    engines = (await client.get("/api/engines")).json()
    if len(engines) > 1 and not args.all:
        print("several engines are running; name one, or --all:", file=sys.stderr)
        for e in engines:
            print(f"  {e['id']}  {e['intent'] or e['config']}", file=sys.stderr)
        return 1
    r = await client.post("/api/engines/stop")
    if r.status_code >= 400:
        return _fail(r)
    for e in r.json():
        print(f"stopped {e['id']}")
    return 0


async def _watch_engine(client: httpx.AsyncClient, args, engine_id: str) -> int:
    """Consume the event stream until this engine settles. Others may be running and
    starting too; their events are not this command's.

    No polling. `docs/design.md` says a client that polls for state is a sign the state
    belongs on the stream, so the ready event carries everything worth printing and this
    never asks the API a second question.
    """
    served = False
    async with client.stream("GET", "/api/events", timeout=None) as stream:
        event = None
        async for line in stream.aiter_lines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ").strip()
                continue
            if not line.startswith("data: "):
                continue
            data = json.loads(line.removeprefix("data: "))
            if data.get("id") != engine_id:
                continue

            if event == "engine.log":
                if args.verbose:
                    print(data["line"], file=sys.stderr)
                continue
            if event != "engine.state":
                continue

            state = data.get("state")
            if state == "ready":
                served = True
                print(f"ready on port {data['port']} in {data['startup_seconds']:.1f}s"
                      f" (compile cache: {data.get('compile_state')})")
                for reclaimed in data.get("reclaimed_shm") or []:
                    print(f"reclaimed abandoned shared memory: {reclaimed}",
                          file=sys.stderr)
                facts = data.get("facts") or {}
                for key in ("available_kv_cache_gib", "kv_cache_size_tokens",
                            "maximum_concurrency", "peak_activation_gib"):
                    if key in facts:
                        print(f"  {key:<26} {facts[key]}")
                if args.once or args.detach:
                    return 0
                print("\nserving; ctrl-c to stop", file=sys.stderr)
            elif state in ("failed", "stopped"):
                if served:
                    return 0
                detail = data.get("failure_summary") or data.get("failure_kind") \
                    or data.get("error") or "no reason reported"
                print(f"failed: {detail}", file=sys.stderr)
                return 1
    return 0 if served else 1


async def cmd_run(client: httpx.AsyncClient, args) -> int:
    """Start an engine and watch until it settles.

    A start is tens of seconds cold and over a minute on a fresh container, so the API
    returns at once and the outcome arrives on the stream.

    The interrupt is handled rather than raised. An engine runs in its own session, so
    Ctrl-C at this terminal never reaches it -- deliberate, since a stray interrupt must
    not be able to kill a serving engine -- which makes stopping it on the way out this
    client's job. Unwinding through a KeyboardInterrupt would leave that undone on a
    closing event loop.
    """
    if args.detach and not args.url:
        # The embedded server is a child of this process: exiting would take it, and its
        # shutdown stops the engine. Detaching is only meaningful against a manager that
        # outlives the client.
        print("error: --detach needs a running manager (--url); without one the server "
              "is part of this command and exits with it", file=sys.stderr)
        return 2

    # A configuration by that name or id, or else an intent, which runs its own.
    body: dict = {"slot": args.slot}
    if (await client.get(f"/api/configs/{args.ref}")).status_code == 200:
        body["ref"] = args.ref
    else:
        body["intent"] = args.ref
    r = await client.post("/api/engines", json=body)
    if r.status_code >= 400:
        return _fail(r)
    engine_id = r.json()["id"]
    stop_url = f"/api/engines/{engine_id}/stop"

    interrupted = asyncio.Event()
    stopping = False
    escalations: set[asyncio.Task] = set()

    def on_signal() -> None:
        # The first signal ends the watch and starts a graceful stop. A further one --
        # while that stop waits for a slow engine -- must not kill this process, or the
        # engine outlives it with nothing left to stop it; it asks for the stop to stop
        # waiting instead.
        if not stopping:
            interrupted.set()
            return
        task = asyncio.ensure_future(
            client.post(stop_url, params={"force": True}, timeout=30.0))
        escalations.add(task)
        task.add_done_callback(escalations.discard)

    loop = asyncio.get_running_loop()
    installed = []
    # SIGHUP as well: a closed terminal or a dropped SSH session sends it, and its default
    # action ends this process with the engine still running and nothing left to stop it.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, on_signal)
            installed.append(sig)

    watcher = asyncio.create_task(_watch_engine(client, args, engine_id))
    waiter = asyncio.create_task(interrupted.wait())
    outcome = 1
    try:
        done, pending = await asyncio.wait({watcher, waiter},
                                           return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        outcome = watcher.result() if watcher in done else 0
    finally:  # noqa: B012
        # Always, including after an interrupt: nothing else will stop the engine.
        # Unless detaching, which is the one case where leaving it running is the point.
        # The handlers stay installed until it is done, so a signal during the stop
        # hurries it rather than interrupting it.
        stopping = True
        if not (args.detach and outcome == 0):
            if interrupted.is_set():
                # After a hangup there is no terminal to write to, and the error from
                # trying must not cost the stop that follows.
                with contextlib.suppress(OSError):
                    print("stopping the engine (interrupt again to stop waiting for it)",
                          file=sys.stderr)
            with contextlib.suppress(Exception):
                await client.post(stop_url, timeout=60.0)
        for task in list(escalations):
            with contextlib.suppress(Exception):
                await task
        for sig in installed:
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.remove_signal_handler(sig)
    return outcome


def cmd_serve(args) -> int:
    """Run the manager. Not an API call -- it is what serves the API.

    Two addresses from one process: the management API, and the router clients are
    pointed at. Both default to loopback, which is not the same as private -- under WSL and
    in containers it is forwarded often -- so both ask who is calling: a login or managing
    key for the API, an API key for the router unless that is switched off.
    """
    from vllm_untwisted.api import create_app
    from vllm_untwisted.api.app import router_for
    from vllm_untwisted.api.serve import bind, by_listener, serve_listeners
    from vllm_untwisted.store import Store

    if (args.host, args.port) == (args.router_host, args.router_port):
        print("error: the management API and the router need different addresses",
              file=sys.stderr)
        return 1
    store = Store(args.store)
    app = create_app(store)
    if not store.users():
        print("no account yet: make one with `untwisted user add NAME` to log in",
              file=sys.stderr)
    if not store.settings()["router_requires_key"]:
        print("the router takes requests without an API key (router_requires_key is off)",
              file=sys.stderr)
    elif not store.keys("serve"):
        print("the router needs an API key and there is none: `untwisted key add NAME`",
              file=sys.stderr)
    router = router_for(app)
    management, routing = bind(args.host, args.port), bind(args.router_host, args.router_port)
    dispatch = by_listener(app, {routing.getsockname()[1]: router.app})
    print(f"management API on http://{args.host}:{management.getsockname()[1]}/api, "
          f"OpenAI endpoint on http://{args.router_host}:{routing.getsockname()[1]}/v1",
          file=sys.stderr)
    asyncio.run(serve_listeners(dispatch, app, [management, routing]))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="untwisted")
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE)
    ap.add_argument("--url", default=DEFAULT_URL,
                    help="a running manager; without it the API is mounted in-process")
    ap.add_argument("--key", default=DEFAULT_KEY,
                    help="a managing key for the manager at --url (or UNTWISTED_KEY)")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="run the manager")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--router-host", default="127.0.0.1",
                   help="where clients reach the OpenAI endpoint")
    p.add_argument("--router-port", type=int, default=8020)
    p.set_defaults(sync=cmd_serve)

    p = sub.add_parser("run", help="start a configuration, or an intent's")
    p.add_argument("ref", help="a configuration, or else an intent, by name or id")
    p.add_argument("--slot", help="the slot to start it in; otherwise the smallest free fit")
    p.add_argument("--once", action="store_true",
                   help="stop as soon as it is healthy (a warmup or measurement pass)")
    p.add_argument("-d", "--detach", action="store_true",
                   help="leave it running and exit (needs --url)")
    p.add_argument("-v", "--verbose", action="store_true", help="stream engine output")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("ps", help="show the running engine")
    p.set_defaults(func=cmd_ps)

    p = sub.add_parser("stop", help="stop an engine, or all of them")
    p.add_argument("id", nargs="?")
    p.add_argument("--all", action="store_true")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("add", help="store a vLLM config file (what `vllm serve --config` takes)")
    p.add_argument("file")
    p.add_argument("name", nargs="?", help="defaults to the file's name")
    p.add_argument("--description")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("slot", help="the GPU budgets engines run in")
    p.add_argument("action", choices=["ls", "add", "rm"], nargs="?", default="ls")
    p.add_argument("name", nargs="?")
    p.add_argument("--gpus", help="GPU indices, e.g. 0 or 0,1")
    p.add_argument("--vram", type=float, help="GiB on each of those GPUs")
    p.add_argument("--description")
    p.set_defaults(func=cmd_slot)

    p = sub.add_parser("user", help="accounts for the management interface")
    p.add_argument("action", choices=["ls", "add", "passwd", "rm"], nargs="?", default="ls")
    p.add_argument("name", nargs="?")
    p.add_argument("--password-stdin", action="store_true",
                   help="read the password from stdin rather than prompting")
    p.set_defaults(func=cmd_user)

    p = sub.add_parser("key", help="API keys for the router, or for this CLI (--manage)")
    p.add_argument("action", choices=["ls", "add", "reset", "enable", "disable", "rm"],
                   nargs="?", default="ls")
    p.add_argument("name", nargs="?", help="a name for a new key; a key's id otherwise")
    p.add_argument("--manage", action="store_true",
                   help="for the management API, on --user's behalf: the CLI with --url")
    p.add_argument("--user", help="the account a managing key acts for")
    p.add_argument("--model", action="append",
                   help="an intent the key may use (repeat); every one without")
    p.add_argument("--extra", action="append", help="an endpoint beyond the OpenAI ones: metrics")
    p.set_defaults(func=cmd_key)

    p = sub.add_parser("intent", help="what clients ask for, by handle")
    p.add_argument("action", choices=["ls", "add", "handle", "rm"], nargs="?", default="ls")
    p.add_argument("name", nargs="?")
    p.add_argument("--handle", help="what clients send as the model")
    p.add_argument("--config", help="the configuration it runs")
    p.add_argument("--description")
    p.add_argument("--model", help="the catalogue base model it runs (repository id)")
    p.add_argument("--mode", action="append", default=[],
                   help="a catalogue mode to expose, NAME or NAME=AS; repeatable")
    p.add_argument("--idle-release", type=float, dest="idle_release",
                   help="minutes idle before its engine is stopped (0 never)")
    p.add_argument("--alias", action="store_true",
                   help="with `handle`: keep the old handle working rather than retiring it")
    need = p.add_argument_group("requirements", "what it needs, to be rendered and fitted")
    need.add_argument("--quant", help="a catalogue quant of its base model")
    need.add_argument("--revision", default="main",
                      help="which of the quant's revisions (see `untwisted revisions`)")
    need.add_argument("--context", type=int, default=32768, help="the longest session")
    need.add_argument("--concurrency", type=int, default=1, help="sequences at once")
    need.add_argument("--kv-reserve", type=float, dest="kv_reserve",
                      help="KV needed in total, as a multiple of the context (default 1)")
    need.add_argument("--tools", action="store_true")
    need.add_argument("--reasoning", action="store_true")
    need.add_argument("--vision", action="store_true")
    need.add_argument("--max-pixels", type=int, dest="max_pixels",
                      help="the largest image, with --vision")
    need.add_argument("--offload-gib", type=float, default=0.0, dest="offload_gib",
                      help="host RAM offloaded weights may take")
    need.add_argument("--offload", help="what may be offloaded: experts, vision")
    need.add_argument("--exclude-kv", action="append", dest="exclude_kv", metavar="DTYPE",
                      help="a KV cache dtype never to use; repeatable")
    need.add_argument("--prefer", metavar="LIST",
                      help="what to maximize above the bounds, first first, of "
                      "performance, kv_precision, context (default kv_precision)")
    need.add_argument("--max-slowdown", type=float, default=10.0, dest="max_slowdown",
                      metavar="PCT", help="with experts offloaded: how much slower than "
                      "fully resident decode may be, estimated (default 10)")
    p.set_defaults(func=cmd_intent)

    p = sub.add_parser("catalogue", help="what is known about base models")
    p.add_argument("model", nargs="?", help="only models whose repo id contains this")
    p.set_defaults(func=cmd_catalogue)

    p = sub.add_parser("spec-sweep", help="which catalogue speculators work, and how well: "
                                          "each started on a kept configuration of its model")
    p.add_argument("--only", nargs="+", action="extend", help="only models whose name holds one of these")
    p.add_argument("--slot", help="measure every one on this slot (default: each on its fit's)")
    p.add_argument("--tokens", type=int, default=2048,
                   help="tokens of reply asked for (2048): a drafter guesses better with "
                        "more of the reply behind it, so a short one reads low")
    p.add_argument("--context", type=int, default=8192,
                   help="the most context a start has: room left for the drafter (8192)")
    p.add_argument("--out", help="where the results and failed starts' logs go "
                                 "(spec-sweep-<time>)")
    p.add_argument("--timeout", type=float, default=900.0, help="seconds a start may take (900)")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1], metavar="N",
                   help="measure at each of these numbers of streams at once (1): a drafter "
                        "pays at small batches, and costs at large ones")
    p.add_argument("--fill", type=int, nargs="+", default=[0], metavar="TOKENS",
                   help="measure after each of these many tokens of context (0): a drafter's "
                        "gain fades at depth")
    p.add_argument("--set", type=option_setting, nargs="+", action="extend", metavar="KEY=VALUE",
                   help="an engine option over every start's, e.g. kv_cache_dtype=fp8; "
                        "KEY= takes it away")
    p.add_argument("--speculators", nargs="+", action="extend", metavar="TEXT",
                   help="only speculators whose method or drafter repo holds one of these "
                        "(e.g. dflash, z-lab/)")
    p.add_argument("--lengths", type=int, nargs="+", metavar="K",
                   help="run each speculator at each of these draft lengths, not its "
                        "catalogue one: whether a longer draft pays, by speedup")
    p.add_argument("--dry-run", action="store_true", help="say what would be measured, and stop")
    p.set_defaults(func=cmd_spec_sweep)
    p = sub.add_parser("image-cost", help="what taking images costs: one model per image "
                                          "processor, started text only and with images")
    p.add_argument("--slot", help="measure every one on this slot (default: each on its fit's)")
    p.add_argument("--only", nargs="*", help="only these image processor types")
    p.add_argument("--timeout", type=float, default=900.0, help="seconds a start may take (900)")
    p.add_argument("--dry-run", action="store_true", help="say what would be measured, and stop")
    p.set_defaults(func=cmd_image_cost)
    p = sub.add_parser("practical", help="the smallest card each catalogue model is practical "
                                         "on, worked out, beside the catalogue's own")
    p.add_argument("--bits-small", type=float, default=4.0,
                   help="bit rate under 5B parameters (4)")
    p.add_argument("--bits", type=float, default=3.0, help="bit rate between (3)")
    p.add_argument("--bits-large", type=float, default=2.0,
                   help="bit rate from 100B parameters (2)")
    p.add_argument("--max-slowdown", type=float, default=0.30,
                   help="experts offloaded: the most decode may be slower than resident (0.30)")
    p.add_argument("--context", type=int, default=32768, help="tokens of context (32768)")
    p.add_argument("--min-kv", default="turboquant_4bit_nc",
                   choices=("turboquant_4bit_nc", "nvfp4", "fp8", "auto"),
                   help="the smallest KV type allowed (turboquant_4bit_nc); KV types a model's "
                        "engines refused are left out besides")
    p.add_argument("--derate", type=float, default=0.0,
                   help="a share off the measured link rate, for slower buses (0)")
    p.set_defaults(func=cmd_practical)

    p = sub.add_parser("render", help="an intent's candidate configurations (tier 1)")
    p.add_argument("intent")
    p.add_argument("--slot", help="one slot rather than every one")
    p.add_argument("--save", metavar="NAME", help="keep the slot's best as a configuration")
    p.add_argument("--link", action="store_true", help="with --save: the intent runs it")
    p.add_argument("--force", action="store_true",
                   help="with --save: keep it even if the estimate says it will not fit")
    p.add_argument("-v", "--verbose", action="store_true", help="show every candidate")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("fit", help="fit an intent to its slots by starting candidates (tier 2)")
    p.add_argument("intent")
    p.add_argument("--slot", help="one slot rather than every one")
    p.add_argument("--limit", type=int, help="try at most this many candidates a slot")
    p.add_argument("--show", action="store_true", help="what earlier fits found")
    p.add_argument("--survey", action="store_true",
                   help="measure one point a slot, predict the rest, keep nothing")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("regress", help="the regression suite: refits judged against the last")
    p.add_argument("action", choices=("suite", "run", "report"))
    p.add_argument("id", nargs="?", help="report: a run, rather than the latest")
    p.add_argument("--set", nargs="*", metavar="HANDLE[:SLOT,SLOT]",
                   help="suite: what it refits -- each intent, and its slots or every one")
    p.add_argument("--detach", action="store_true",
                   help="run: leave it running on the manager given by --url")
    p.set_defaults(func=cmd_regress)

    p = sub.add_parser("revisions", help="the revisions of a catalogue quant, from the hub")
    p.add_argument("model", help="the base model, by repository id")
    p.add_argument("quant", help="the quant's name in the catalogue")
    p.set_defaults(func=cmd_revisions)

    p = sub.add_parser("facts", help="what a checkpoint is, from its headers")
    p.add_argument("repo")
    p.add_argument("revision")
    p.add_argument("--context", type=int, default=32768,
                   help="tokens to estimate one sequence's KV cache for")
    p.add_argument("--refresh", action="store_true", help="read it again, not from cache")
    p.add_argument("--json", action="store_true", help="the facts as read")
    p.set_defaults(func=cmd_facts)

    p = sub.add_parser("import-sh", help="read invocations out of shell scripts")
    p.add_argument("files", nargs="+")
    p.add_argument("-n", "--dry-run", action="store_true")
    p.set_defaults(func=cmd_import_sh)

    p = sub.add_parser("ls"); p.set_defaults(func=cmd_ls)

    p = sub.add_parser("show"); p.add_argument("ref")
    p.add_argument("--runs", type=int, default=5); p.set_defaults(func=cmd_show)

    p = sub.add_parser("lint"); p.add_argument("ref", nargs="?")
    p.set_defaults(func=cmd_lint)

    p = sub.add_parser("export"); p.add_argument("ref", nargs="?")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("import-json"); p.add_argument("file")
    p.set_defaults(func=cmd_import_json)

    p = sub.add_parser("rename"); p.add_argument("ref"); p.add_argument("name")
    p.set_defaults(func=cmd_rename)

    p = sub.add_parser("rm"); p.add_argument("ref"); p.set_defaults(func=cmd_rm)

    p = sub.add_parser("api", help="call any endpoint")
    p.add_argument("path")
    p.add_argument("-X", "--method", default="GET")
    p.add_argument("-d", "--data")
    p.set_defaults(func=cmd_api)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(args, "sync"):
        return args.sync(args)

    async def go() -> int:
        async with connect(args) as client:
            return await args.func(client, args)

    return asyncio.run(go())


if __name__ == "__main__":
    sys.exit(main())
