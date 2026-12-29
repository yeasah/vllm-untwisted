"""The KV benchmark: what each KV cache format costs in quality, capacity and speed, on any
vLLM stack, measured the same way on each.

The appliance chooses a KV format per fit from a ladder (`requirements.KV_DTYPES`) priced by
constants (`facts.KV_DTYPE_BYTES`, `facts.kv_decode_time`). Those came from the plugin's
measurements (its docs/kv-formats.md), which covered quality only, on one small model; this
carries its paired instruments over and adds what a fit actually trades -- tokens held at a
budget, memory beyond the blocks, prefill and decode against depth -- and runs them against a
stack named by its interpreter, so a release, the fork or a PR's branch are all just targets.

- `runner.py`: one cell, one engine, run under the stack's python (`-I`, no untwisted).
- `plan.py`: the cells -- stacks x models x formats x instruments, chosen, not gridded.
- `report.py`: paired quality, capacity and speed tables, beside the constants assumed.

    python -m vllm_untwisted.kvbench run manifold --stack m030=PYTHON --out DIR --gpus 0,1
    python -m vllm_untwisted.kvbench report DIR

Findings: docs/kv-formats.md.
"""
