"""Fetch from the Hugging Face hub, in the engine's environment.

Run as a script under the engine's interpreter, as `probe.py` is, because that is where the
means are: `huggingface_hub`, and vLLM's own source tree. The manager's environment has
neither, and should not grow them to read a few files.

What it fetches is never kept by untwisted as a copy (`docs/design/catalogue.md`, "What the
catalogue is for"): the hub is the authority and its cache is the cache. Each operation
answers with where the thing is and the revision it was read at, which is what callers pin.

    python -I hub_fetch.py '{"op": "template", "type": "hf_repo", "repo": ..., ...}'
    python -I hub_fetch.py '{"op": "base_template", "repo": ..., "path": ..., "revision": ...}'
    python -I hub_fetch.py '{"op": "adapter", "repo": ..., "path": ..., "revision": ...}'
    python -I hub_fetch.py '{"op": "size", "repo": ..., "revision": ...}'
    python -I hub_fetch.py '{"op": "snapshot", "repo": ..., "revision": ...}'
    python -I hub_fetch.py '{"op": "shared", "cache": ..., "sweep": [...] | "all" | null}'
    python -I hub_fetch.py '{"op": "bucket_file", "bucket": ..., "path": ...}'
    python -I hub_fetch.py '{"op": "commits", "repo": ..., "revision": ..., "since": ...}'
    python -I hub_fetch.py '{"op": "text", "repo": ..., "path": ..., "revision": ...}'
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

#: Hugging Face's default name for a repo's chat template. An entry names a path only when
#: the template is not this -- and then must -- since the default name stays put however
#: the repo grows, where "the only template there" stops being true the day one is added.
DEFAULT_TEMPLATE = "chat_template.jinja"

#: What an adapter is made of, relative to its directory: enough for vLLM to load it, and
#: not the rest of a repo that may hold many (one in the seed keeps a dozen trials beside it).
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin",
                 "tokenizer*", "special_tokens_map.json", "added_tokens.json")


def _commit(local: Path, fallback: str | None) -> str | None:
    """The commit a cached file was read at: .../snapshots/<commit>/..."""
    parts = local.parts
    return parts[parts.index("snapshots") + 1] if "snapshots" in parts else fallback


def template(entry: dict) -> dict:
    if entry.get("type") == "vllm":
        import vllm

        package = Path(vllm.__file__).parent
        for root in (package, package.parent):
            if (root / entry["path"]).is_file():
                return {"text": (root / entry["path"]).read_text(),
                        "revision": f"vllm {vllm.__version__}", "path": entry["path"]}
        raise SystemExit(f"vLLM {vllm.__version__} has no {entry['path']} in this installation")
    if entry.get("type") != "hf_repo":
        raise SystemExit(f"no way to fetch a template of type {entry.get('type')!r}")

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    repo, path = entry["repo"], entry.get("path") or DEFAULT_TEMPLATE
    try:
        # The cache first: a start reads what is here, and asks the hub only for what is
        # not -- when the appliance freshens what it holds is its own decision, not each
        # start's (docs/design/engines.md, "Engines never ask the hub").
        local = Path(hf_hub_download(repo, path, revision=entry.get("revision"),
                                     local_files_only=True))
    except LocalEntryNotFoundError:
        local = None
    try:
        local = local or Path(hf_hub_download(repo, path, revision=entry.get("revision")))
    except LocalEntryNotFoundError as exc:
        # Not "the repo has no such file": it is not in the cache, and the hub could not
        # be asked. Caught first, since it is a kind of EntryNotFoundError.
        raise SystemExit(f"cannot fetch {path} from {repo}: not in the cache, and the hub "
                         f"is not reachable ({exc})") from None
    except EntryNotFoundError:
        if entry.get("path"):
            raise SystemExit(f"{repo} has no {path}") from None
        raise SystemExit(f"{repo} has no {DEFAULT_TEMPLATE} at its root; its catalogue "
                         f"entry has to name the template's path") from None
    except Exception as exc:  # offline and not cached, no such repo, no such revision
        raise SystemExit(f"cannot fetch {path} from {repo}: {exc}") from exc
    return {"text": local.read_text(), "revision": _commit(local, entry.get("revision")),
            "path": path}


#: Where a base model's template may be, in the order Hugging Face reads them: its own file,
#: a processor's `chat_template.json`, or a string in the tokenizer's config -- the oldest
#: form. A catalogue entry names a path only for a template none of these hold (Qwen4's
#: Jinja copy is in `tokenizer-compat/`, its own template being Python).
BASE_TEMPLATE_SOURCES = (DEFAULT_TEMPLATE, "chat_template.json", "tokenizer_config.json")


def _download(repo: str, path: str, revision: str | None,
              offline: bool = False) -> Path | None:
    """A file from the cache, else the hub -- unless `offline`; None where the repo has no
    such file. Raises where it cannot be known -- not cached, and the hub not asked or not
    reachable."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    try:
        return Path(hf_hub_download(repo, path, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError:
        pass
    except EntryNotFoundError:  # the cache knows the commit has no such file
        return None
    if offline:
        raise SystemExit(f"{path} from {repo} is not in the cache")
    try:
        return Path(hf_hub_download(repo, path, revision=revision))
    except LocalEntryNotFoundError as exc:
        raise SystemExit(f"cannot fetch {path} from {repo}: not in the cache, and the hub "
                         f"is not reachable ({exc})") from None
    except EntryNotFoundError:
        return None
    except Exception as exc:  # no such repo, no such revision, gated
        raise SystemExit(f"cannot fetch {path} from {repo}: {_one_line(exc)}") from None


def _embedded(local: Path) -> str | None:
    """The template a JSON file holds: a string, or the default of several named ones."""
    found = json.loads(local.read_text()).get("chat_template")
    if isinstance(found, list):
        named = {t.get("name"): t.get("template") for t in found if isinstance(t, dict)}
        found = named.get("default")
    return found if isinstance(found, str) and found.strip() else None


def base_template(entry: dict) -> dict:
    """A base model's own chat template, which an engine serving any quant of it starts with
    in place of the quant's (`docs/design/catalogue.md`, "The base model's template, not the
    quant's"): its text, the revision and path it was read at, a file holding it -- what
    vLLM is given, since a template given as text is unescaped on the way in -- and the
    directory of the same revision's `generation_config.json`, if it has one.

    Each source is settled, cache then hub, before the next is tried: a template in the
    tokenizer's config is the repo's only when it has no file of its own, which a cache
    holding the one and not the other cannot say."""
    import hashlib

    from huggingface_hub import constants

    repo, revision, offline = entry["repo"], entry.get("revision"), bool(entry.get("offline"))
    for path in ([entry["path"]] if entry.get("path") else BASE_TEMPLATE_SOURCES):
        local = _download(repo, path, revision, offline)
        if local is None:
            continue
        text = local.read_text() if path.endswith(".jinja") else _embedded(local)
        if text is None:
            continue
        revision = _commit(local, revision)
        if not path.endswith(".jinja"):
            digest = hashlib.sha256(text.encode()).hexdigest()
            local = Path(constants.HF_HOME) / "untwisted" / "templates" / f"{digest}.jinja"
            if not local.is_file():
                local.parent.mkdir(parents=True, exist_ok=True)
                part = local.with_name(f"{local.name}.{os.getpid()}.part")
                part.write_text(text)
                part.replace(local)
        generation = _download(repo, "generation_config.json", revision, offline)
        return {"text": text, "revision": revision, "path": path, "file": str(local),
                "generation": str(generation.parent) if generation else None}
    if entry.get("path"):
        raise SystemExit(f"{repo} has no {entry['path']}")
    raise SystemExit(f"{repo} has no chat template: none of {', '.join(BASE_TEMPLATE_SOURCES)} "
                     f"holds one")


def adapter(entry: dict) -> dict:
    """Download an adapter's own files into the cache, and say where they are."""
    from huggingface_hub import snapshot_download

    sub = entry.get("path")
    prefix = f"{sub}/" if sub else ""
    try:
        snap = Path(snapshot_download(entry["repo"], revision=entry.get("revision"),
                                      allow_patterns=[prefix + f for f in ADAPTER_FILES]))
    except Exception as exc:
        raise SystemExit(f"cannot download {entry['repo']}{'/' + sub if sub else ''}: "
                         f"{exc}") from exc
    local = snap / sub if sub else snap
    if not (local / "adapter_config.json").is_file():
        raise SystemExit(f"{entry['repo']}{'/' + sub if sub else ''} has no adapter_config.json")
    return {"path": str(local), "revision": _commit(snap, entry.get("revision"))}


def adapter_config(entry: dict) -> dict:
    """An adapter's `adapter_config.json` alone -- its rank and targets, read ahead of
    choosing it, without its weights."""
    from huggingface_hub import hf_hub_download

    sub = entry.get("path")
    name = f"{sub}/adapter_config.json" if sub else "adapter_config.json"
    try:
        local = Path(hf_hub_download(entry["repo"], name, revision=entry.get("revision")))
    except Exception as exc:
        raise SystemExit(f"cannot read {entry['repo']}'s {name}: {exc}") from exc
    return {"config": json.loads(local.read_text())}


#: What a card's front matter says that the hub shows on it, as tags, in the hub's order:
#: what it does, what loads it, its own tags, what it was trained on, its languages, its
#: license.
CARD_META = ("pipeline_tag", "library_name", "tags", "datasets", "language", "license")


def readme(request: dict) -> dict:
    """A repo's README.md: its model card, shown in place since the hub's pages refuse to
    be framed. Its front matter -- the metadata block between `---` lines -- is not part of
    the text; what the hub shows of it as tags is returned beside it, each a list of
    strings. A block that does not parse is passed over, as the hub would show none."""
    from huggingface_hub import hf_hub_download

    try:
        local = Path(hf_hub_download(request["repo"], "README.md",
                                     revision=request.get("revision")))
    except Exception as exc:
        raise SystemExit(f"cannot read {request['repo']}'s README.md: {exc}") from exc
    text = local.read_text(errors="replace")
    meta: dict[str, list[str]] = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            meta = _card_meta(text[3:end])
            text = text[end + 4:].lstrip("\n")
    return {"text": text, "meta": meta}


def _card_meta(block: str) -> dict[str, list[str]]:
    try:
        import yaml
        found = yaml.safe_load(block)
    except Exception:
        return {}
    if not isinstance(found, dict):
        return {}
    out = {}
    for key in CARD_META:
        value = found.get(key)
        values = [value] if isinstance(value, (str, int, float)) else value
        if isinstance(values, list):
            kept = [str(v) for v in values if isinstance(v, (str, int, float)) and str(v).strip()]
            if kept:
                out[key] = kept
    return out


def branches(request: dict) -> dict:
    """A repo's branches, as the hub lists them now. EXL3 repos publish a branch per bit
    rate, so this is the list of what can be chosen."""
    from huggingface_hub import list_repo_refs

    try:
        refs = list_repo_refs(request["repo"])
    except Exception as exc:
        raise SystemExit(f"cannot list {request['repo']}'s branches: {exc}") from exc
    return {"branches": sorted(b.name for b in refs.branches),
            # What each branch is now: an eval of an earlier commit reads as stale.
            "commits": {b.name: b.target_commit for b in refs.branches}}


def size(request: dict) -> dict:
    """What a revision's files come to, as the hub lists them: what a download is out of."""
    from huggingface_hub import HfApi

    from fnmatch import fnmatch

    total, commit = 0, None
    for part in _parts(request):
        try:
            info = HfApi().model_info(part["repo"], revision=part.get("revision"),
                                      files_metadata=True)
        except Exception as exc:
            raise SystemExit(f"cannot read {part['repo']}@{part.get('revision')}: {exc}") from exc
        allow, ignore = part.get("allow"), part.get("ignore") or ()

        def counted(name: str) -> bool:
            return (allow is None or any(fnmatch(name, a) for a in allow)) and \
                not any(fnmatch(name, i) for i in ignore)
        total += sum(s.size or 0 for s in info.siblings or [] if counted(s.rfilename))
        commit = commit or info.sha
    return {"bytes": total, "commit": commit}


def _parts(request: dict) -> list[dict]:
    """The request, and what it says to fetch `then` -- of the same repo: a quant without
    its n-gram tables, then another revision's (`ngram_share`)."""
    keys = ("repo", "repo_type")
    return [request, *({**{k: request.get(k) for k in keys}, **then}
                       for then in request.get("then") or ())]


def _progress_class(path: str):
    """A tqdm that draws nothing and keeps the bytes it is told of in a file the manager
    reads: huggingface_hub's `snapshot_download` sums its files' bytes into two bars made
    with the `tqdm_class` it is given -- those received from the network, and those
    written, reconstructed, to the cache. Measured on disk instead, Xet's buffering showed
    nothing for minutes and then hundreds of MiB at once (the user, 2026-12-12). A real
    tqdm: the library asks its bars for more than updates (its rate, a postfix)."""
    import time

    from tqdm.auto import tqdm

    counts = {"transfer": 0, "written": 0}
    last = [0.0]

    def flush(force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - last[0] < 0.5:
            return
        last[0] = now
        with open(f"{path}.tmp", "w") as f:
            json.dump(counts, f)
        os.replace(f"{path}.tmp", path)

    class Progress(tqdm):
        def __init__(self, *args, **kwargs):
            what = str(kwargs.get("desc") or "").lower()
            self._kind = ("transfer" if what.startswith("downloading bytes")
                          else "written" if what.startswith("reconstruct") else None)
            kwargs["file"] = open(os.devnull, "w")
            kwargs.pop("name", None)
            super().__init__(*args, **kwargs)
            if self._kind and kwargs.get("initial"):
                counts[self._kind] += kwargs["initial"]

        def update(self, n=1):
            if getattr(self, "_kind", None):
                counts[self._kind] += n or 0
                flush()
            return super().update(n)

    Progress.flush = staticmethod(flush)
    return Progress


def whoami(request: dict) -> dict:
    """Whom the token in this environment (`HF_TOKEN`) belongs to, as the hub says."""
    from huggingface_hub import HfApi
    try:
        return {"name": HfApi().whoami()["name"]}
    except Exception as exc:
        raise SystemExit(f"the hub would not say whose token it is: {_one_line(exc)}") from exc


def snapshot(request: dict) -> dict:
    """Download a revision into the cache -- whole, as an engine serving it will read it, or
    only the files `allow` names (an eval set's one model, without its traces), or all but
    those `ignore` names (a quant without the n-gram tables it takes from another). With
    `progress`, a file to keep the bytes received and written in, as they come
    (`_progress_class`)."""
    from huggingface_hub import snapshot_download

    extra = {}
    if request.get("progress"):
        extra["tqdm_class"] = _progress_class(request["progress"])
    try:
        local = None
        for part in _parts(request):
            got = Path(snapshot_download(part["repo"], revision=part.get("revision"),
                                         repo_type=part.get("repo_type"),
                                         allow_patterns=part.get("allow"),
                                         ignore_patterns=part.get("ignore"), **extra))
            local = local or got
        if extra:
            extra["tqdm_class"].flush(force=True)
    except Exception as exc:
        from huggingface_hub.errors import RevisionNotFoundError
        if isinstance(exc, RevisionNotFoundError):
            # A commit held to that the hub has dropped: its history rewritten under it.
            raise SystemExit(f"{request['repo']} no longer has {request.get('revision')}, "
                             f"the commit it is held to -- its history was rewritten, or the "
                             f"branch deleted: check for updates to review what is there "
                             f"now") from None
        raise SystemExit(f"cannot download {request['repo']}@{request.get('revision')}: "
                         f"{exc}") from exc
    return {"path": str(local), "revision": _commit(local, request.get("revision"))}


#: What a checkpoint's weights are, among its files.
WEIGHT_FILES = (".safetensors", ".gguf", ".bin")


def weights_commit(request: dict) -> dict:
    """The last commit that touched a revision's weights -- its own `files`, for one GGUF
    quant among many in a repo -- so a branch that only gained a README has not moved."""
    from huggingface_hub import HfApi

    api, revision = HfApi(), request.get("revision") or "main"
    try:
        files = request.get("files") or [
            s.rfilename for s in api.model_info(request["repo"], revision=revision).siblings or []
            if s.rfilename.endswith(WEIGHT_FILES)]
        infos = api.get_paths_info(request["repo"], files, revision=revision, expand=True)
    except Exception as exc:
        raise SystemExit(f"cannot read {request['repo']}@{revision}: {exc}") from exc
    last = [i.last_commit for i in infos if getattr(i, "last_commit", None)]
    newest = max(last, key=lambda c: c.date, default=None)
    return {"commit": newest.oid if newest else None}


def shared(request: dict) -> dict:
    """The shared blob store of huggingface_hub 2.x (`storage.py`): what it holds that no
    repo links any more, and -- with `sweep` the payloads to collect, or "all" for every one
    unreferenced -- collected, by the library's own sweep, which locks each payload and
    re-reads its manifest so a download relinking it meanwhile wins. Without a library that
    knows the store, says so and touches nothing."""
    cache = Path(request["cache"])
    try:
        from huggingface_hub.utils import _shared_blobs as sb
        sweep_one, unreferenced = sb.sweep_shared_blob, sb.unreferenced_shared_blobs
    except (ImportError, AttributeError):
        return {"available": False}
    left = {str(k): int(v) for k, v in unreferenced(cache).items()}
    out = {"available": True, "freed": 0, "swept": 0}
    wanted = request.get("sweep")
    targets = list(left) if wanted == "all" else list(wanted or [])
    for path in targets:
        # Under the cache as given: the library takes nothing outside it, and a payload
        # named by its resolved path -- the cache behind a symlink, as `storage` reads it --
        # is outside it, and quietly kept (the user's ~/.cache/huggingface, 2026-12-11).
        p = Path(path)
        freed = sweep_one(cache / "blobs" / p.parent.name / p.name, cache_dir=cache)
        out["freed"] += freed
        out["swept"] += 1 if freed else 0
    if targets:
        left = {str(k): int(v) for k, v in unreferenced(cache).items()}
    out.update(unreferenced=len(left), unreferenced_bytes=sum(left.values()))
    return out


def _one_line(exc: Exception) -> str:
    """The hub's errors run to several lines; the caller reads only the last."""
    return " ".join(str(exc).split())


def files(request: dict) -> dict:
    """A revision's files as the hub has them now, each by the name the cache gives its blob
    -- an LFS file's sha256, any other's git blob id -- and the commit the branch is at: what
    the cache's snapshot is compared with, file by file (`cache-freshness`)."""
    from huggingface_hub import HfApi

    from huggingface_hub.errors import RevisionNotFoundError

    api, repo, revision = HfApi(), request["repo"], request.get("revision") or "main"
    try:
        info = api.model_info(repo, revision=revision)
        tree = api.list_repo_tree(repo, revision=revision, recursive=True)
        out, sizes = {}, {}
        for entry in tree:
            if getattr(entry, "type", "file") != "file" and not hasattr(entry, "blob_id"):
                continue
            lfs = getattr(entry, "lfs", None)
            etag = (getattr(lfs, "sha256", None) or (lfs or {}).get("sha256")
                    if lfs is not None else None) or getattr(entry, "blob_id", None)
            if etag:
                out[entry.path] = etag
                sizes[entry.path] = getattr(entry, "size", None)
    except RevisionNotFoundError:
        # Asked of a commit held to: the hub has dropped it (`pins.py`).
        return {"commit": None, "files": {}, "sizes": {}, "gone": True}
    except Exception as exc:
        raise SystemExit(f"cannot read {repo}@{revision}: {_one_line(exc)}") from exc
    return {"commit": info.sha, "files": out, "sizes": sizes}


#: How far back a branch's history is read for the commits since one held to.
COMMITS_LIMIT = 100


def commits(request: dict) -> dict:
    """A branch's commits, newest first, back to `since` -- what an update would take, to be
    read before it is approved: each one's id, title, message, authors and date. `found`
    says whether `since` was reached: not, where history was rewritten under it, or it is
    further back than is read."""
    from huggingface_hub import HfApi

    repo, since = request["repo"], request.get("since")
    try:
        listed = HfApi().list_repo_commits(repo, revision=request.get("revision") or "main")
    except Exception as exc:
        raise SystemExit(f"cannot list {repo}'s commits: {_one_line(exc)}") from exc
    out, found = [], False
    for c in listed[:COMMITS_LIMIT]:
        if since and c.commit_id == since:
            found = True
            break
        out.append({"id": c.commit_id, "title": c.title, "message": c.message,
                    "authors": list(c.authors or []),
                    "date": c.created_at.isoformat() if c.created_at else None})
    return {"commits": out, "found": found}


#: The largest file shown as text in a review.
TEXT_LIMIT = 512 * 1024


def text(request: dict) -> dict:
    """A small file's text at a commit, to be read beside another: what changed in a
    config or a template is the point of reviewing it. Not for weights, nor anything over
    `TEXT_LIMIT`; None where it is not text, or not there."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    repo, path, revision = request["repo"], request["path"], request["revision"]
    try:
        [info] = HfApi().get_paths_info(repo, [path], revision=revision) or [None]
    except ValueError:
        info = None
    except Exception as exc:
        raise SystemExit(f"cannot read {path} from {repo}@{revision}: {_one_line(exc)}") from exc
    if info is None:
        return {"text": None, "why": "not in that commit"}
    if (getattr(info, "size", 0) or 0) > TEXT_LIMIT:
        return {"text": None, "why": f"{info.size} bytes: too large to show"}
    try:
        local = Path(hf_hub_download(repo, path, revision=revision))
        return {"text": local.read_text()}
    except EntryNotFoundError:
        return {"text": None, "why": "not in that commit"}
    except UnicodeDecodeError:
        return {"text": None, "why": "not text"}
    except Exception as exc:
        raise SystemExit(f"cannot read {path} from {repo}@{revision}: {_one_line(exc)}") from exc


def bucket_hash(request: dict) -> dict:
    """A bucket file's hash on the hub now, and the one the copy kept here was fetched at
    (`bucket_file`): whether a fresh read would bring anything new."""
    from huggingface_hub import HfApi, constants

    bucket, path = request["bucket"], request["path"]
    local = Path(constants.HF_HOME) / "untwisted" / "buckets" / bucket / path
    stamp = local.with_name(local.name + ".hash")
    try:
        meta = HfApi().get_bucket_file_metadata(bucket, path)
    except Exception as exc:
        raise SystemExit(f"cannot read {path} from the bucket {bucket}: {_one_line(exc)}") from exc
    xet = getattr(meta, "xet_file_data", None)
    return {"hub": getattr(xet, "file_hash", None) or f"size:{meta.size}",
            "here": stamp.read_text() if stamp.is_file() else None}


def bucket_file(request: dict) -> dict:
    """A file published to a bucket on the hub -- the LoRA index, or one repo's record in it
    (`docs/design/catalogue.md`, "LoRAs come from an index of the hub") -- kept under
    HF_HOME beside the hub's cache, not in it, and downloaded again only when the bucket's
    copy has changed. When the hub cannot be reached, the copy last read is the answer, with
    why it may be stale."""
    import os

    from huggingface_hub import HfApi, constants

    api, bucket, path = HfApi(), request["bucket"], request["path"]
    local = Path(constants.HF_HOME) / "untwisted" / "buckets" / bucket / path
    stamp = local.with_name(local.name + ".hash")
    try:
        meta = api.get_bucket_file_metadata(bucket, path)
    except Exception as exc:
        if local.is_file():
            return {"path": str(local), "stale": _one_line(exc)}
        raise SystemExit(f"cannot read {path} from the bucket {bucket}: {_one_line(exc)}") from exc
    xet = getattr(meta, "xet_file_data", None)
    current = getattr(xet, "file_hash", None) or f"size:{meta.size}"
    if local.is_file() and stamp.is_file() and stamp.read_text() == current:
        return {"path": str(local), "stale": None}
    local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_name(f"{local.name}.{os.getpid()}.part")
    try:
        api.download_bucket_files(bucket, [(path, str(part))], raise_on_missing_files=True)
        part.replace(local)
    except Exception as exc:
        part.unlink(missing_ok=True)
        raise SystemExit(f"cannot download {path} from the bucket {bucket}: "
                         f"{_one_line(exc)}") from exc
    stamp.write_text(current)
    return {"path": str(local), "stale": None}


def main(argv: list[str]) -> None:
    request = json.loads(argv[1])
    op = request.pop("op")
    if op == "template":
        out = template(request)
    elif op == "base_template":
        out = base_template(request)
    elif op == "adapter":
        out = adapter(request)
    elif op == "adapter_config":
        out = adapter_config(request)
    elif op == "readme":
        out = readme(request)
    elif op == "branches":
        out = branches(request)
    elif op == "size":
        out = size(request)
    elif op == "snapshot":
        out = snapshot(request)
    elif op == "whoami":
        out = whoami(request)
    elif op == "weights_commit":
        out = weights_commit(request)
    elif op == "shared":
        out = shared(request)
    elif op == "bucket_file":
        out = bucket_file(request)
    elif op == "files":
        out = files(request)
    elif op == "bucket_hash":
        out = bucket_hash(request)
    elif op == "commits":
        out = commits(request)
    elif op == "text":
        out = text(request)
    else:
        raise SystemExit(f"no operation {op!r}")
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main(sys.argv)
