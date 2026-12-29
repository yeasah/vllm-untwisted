"""`python -m vllm_untwisted.kvbench {list,run,report}`: see the package's docstring."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from vllm_untwisted.kvbench import plan as P
from vllm_untwisted.kvbench import report as R
from vllm_untwisted.kvbench import sweep as S


def _pairs(items: list[str], what: str) -> dict[str, str]:
    out = {}
    for item in items:
        k, sep, v = item.partition("=")
        if not sep:
            raise SystemExit(f"{what} {item!r}: expected NAME=VALUE")
        out[k] = v
    return out


def _cells(args) -> list[P.Cell]:
    cells = P.plan(args.plan, args.as_stack)
    if args.only:
        pat = re.compile(args.only)
        cells = [c for c in cells if pat.search(c.key)]
    return cells


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vllm_untwisted.kvbench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("list", "run"):
        p = sub.add_parser(name)
        p.add_argument("plan", choices=sorted(P.PLANS))
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--as-stack", help="the stack name the plan's cells take (its default otherwise)")
        p.add_argument("--only", help="a regular expression over cell names")
    run = sub.choices["run"]
    run.add_argument("--stack", action="append", default=[], metavar="NAME=PYTHON",
                     help="the interpreter of a stack the plan names")
    run.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                     help="set in every runner's environment")
    run.add_argument("--gpus", default="0", help="cards to run on, one cell at a time each (0,1)")
    run.add_argument("--retry-failed", action="store_true")
    run.add_argument("--rerun-stale", action="store_true",
                     help="rerun cells whose request has changed, keeping the old file aside")
    run.add_argument("--timeout", type=float, help="seconds a cell may take")
    rep = sub.add_parser("report")
    rep.add_argument("out", type=Path)
    rep.add_argument("--ignore", action="append", default=[], metavar="FIELD",
                     help="an identity field (or prefix) that does not split stacks, e.g. "
                          "pkg.vllm-exl3-plugin")
    args = ap.parse_args(argv)

    if args.cmd == "report":
        sys.stdout.write(R.report(args.out, tuple(args.ignore)))
        return 0
    cells = _cells(args)
    if args.cmd == "list":
        for c in cells:
            print(f"{S.status(c, args.out):8} {c.key}")
        return 0
    opts = S.Options(stacks=_pairs(args.stack, "--stack"), out=args.out,
                     gpus=tuple(g for g in args.gpus.split(",") if g),
                     retry_failed=args.retry_failed, rerun_stale=args.rerun_stale,
                     env=_pairs(args.env, "--env"), timeout=args.timeout)
    counts = S.sweep(cells, opts, say=lambda s: print(s, flush=True))
    print(f"done: {counts}")
    return 0 if not counts.get(S.FAILED) else 1


if __name__ == "__main__":
    sys.exit(main())
