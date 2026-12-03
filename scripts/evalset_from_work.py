#!/usr/bin/env python3
"""An eval set (`vllm_untwisted/evals.py`) from a vllm-exl3-plugin quantization job's results.

    scripts/evalset_from_work.py WORK/<job>/main OUT --own-repo yeasah/Qwen3.8-27B-exl3

A stand-in until eval sets are published on their own: the job's `qb_*.json` copied with the
model card's own rungs -- labelled bare, for the card's ladder -- relabelled as references to
the repo they were published to, `ref:<own-repo>@<rung>`, like every other checkpoint scored;
and a manifest of the commit each was scored at, from the arms' sources in the qbench project
files: a cached snapshot's directory, an explicit repo and revision, or -- for a rung scored
from its working directory before upload -- the commit the HF cache's ref for it names now.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import yaml

SNAPSHOT = re.compile(r"models--(?P<org>[^/]+?)--(?P<name>[^/]+)/snapshots/(?P<commit>[0-9a-f]{40})")


def hub_cache() -> Path:
    if cache := os.environ.get("HF_HUB_CACHE"):
        return Path(cache)
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def cached_ref(repo: str, revision: str) -> str | None:
    ref = hub_cache() / f"models--{repo.replace('/', '--')}" / "refs" / revision
    return ref.read_text().strip() if ref.is_file() else None


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("main", help="a job's main/ directory")
    ap.add_argument("out", help="the eval set's directory, made if missing")
    ap.add_argument("--own-repo", required=True, help="where the card's own rungs were published")
    args = ap.parse_args(argv)
    src, out = Path(args.main), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    arms: dict[str, dict] = {}
    for y in sorted(glob.glob(str(src / "qbench-*.yaml"))):
        for m in (yaml.safe_load(open(y)) or {}).get("models", []):
            arms.setdefault(m["label"], m)

    def relabel(label: str, group: str | None) -> str:
        if label.startswith(("ref:", "thr:", "baseline:")) or group in ("reference", "noise_floor"):
            return label
        if label in ("HF BF16", "Noise floor"):
            return label
        return f"ref:{args.own_repo}@{label}"

    manifest = {}
    for label, arm in arms.items():
        new = relabel(label, arm.get("group"))
        if new == label and not label.startswith(("ref:", "thr:")):
            continue
        source = arm.get("source")
        m = SNAPSHOT.search(source) if isinstance(source, str) else None
        repo_rev = new.split(":", 1)[1]
        repo, _, revision = repo_rev.partition("@")
        if m:
            commit = m["commit"]
        elif arm.get("repo") and arm.get("revision"):
            repo, commit = arm["repo"], arm["revision"]
            revision = revision or None
        elif new.startswith(f"ref:{args.own_repo}@"):
            commit = cached_ref(args.own_repo, revision)
        else:
            commit = None
        manifest[new] = {"repo": repo, "revision": revision or None, "commit": commit}

    for path in sorted(src.glob("qb_*.json")):
        rows = json.loads(path.read_text())
        for r in rows:
            r["label"] = relabel(r["label"], r.get("group"))
        (out / path.name).write_text(json.dumps(rows))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    missing = [k for k, v in manifest.items() if not v["commit"]]
    print(f"{len(manifest)} checkpoints scored; {len(missing)} without a commit"
          + (f": {', '.join(missing)}" if missing else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
