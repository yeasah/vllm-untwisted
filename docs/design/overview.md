# Overview: the manager is the commodity; the sizing is the product

Split from `docs/design.md` on 2026-12-10, as written; `docs/design.md` is now the index of these files.

## The bugs worth fixing here are the ones that scale inversely with VRAM

0.4 GiB of misattributed activation is a rounding error on a datacenter card and 14% of
context on a 16 GiB one. The same defect, the same patch, and a completely different
case for spending a week on it.

That asymmetry is not a complaint about upstream -- it is a correct prioritization given
who upstream serves, and it will keep being correct. It is the reason this project finds
things worth fixing that are not worth fixing to anyone else, and the reason carrying a
fork is a standing cost rather than a temporary one.

Two working rules follow, and they pull in opposite directions:

- **Still check upstream first.** This stack has repeatedly paid for maintaining what
  upstream was already maintaining, and staleness has cost more than churn.
- **But do not wait on a fix whose magnitude only matters here.** When a defect's
  significance scales inversely with the reporter's VRAM budget, "reported upstream" is
  not a plan. Report it, then carry the workaround, and expect to carry it.

The corollary for measurement: the appliance has to be able to detect these itself,
because nobody else's CI will. That is most of the argument for the fit tiers being
instruments rather than estimators.

## Scope, and the boundary below it

untwisted is downstream of `vllm-exl3-plugin` and its siblings. It does not pull
stock vLLM: the engine environment is the patched fork plus the plugins, which is
why "pull an image, pass a model id" -- vLLMManager's model -- does not transfer.
The container *is* the engine environment.

The corollary is that model selection cannot be "any HuggingFace model." It has to
route quant format to backend, and know which formats the shipped plugins serve.
That routing table is appliance knowledge; nothing upstream has it.

## What the neighbours do, and the seam between them

| project | what it does | what to take |
|---|---|---|
| [Easy-vLLM](https://github.com/inboxpraveen/Easy-vLLM) | static page: parses `config.json`, estimates fit, emits a `vllm serve` line | the *framing* -- the output is a verdict ("77 concurrent at 5,120 tokens"), not a flag form |
| [vLLMManager](https://github.com/ddunford/vLLMManager) | React/Express/SQLite, one Docker container per instance | port-range allocation; config persisted so state survives a manager restart |
| [vllm-playground](https://github.com/micytao/vllm-playground) | FastAPI UI, omni/multimodal in a minimal env | the engine runtime abstracted three ways: subprocess \| container \| remote |
| [guidellm](https://github.com/vllm-project/guidellm) | load generator; TTFT/ITL distributions, sweep mode | take as a dependency. It measures and explicitly does not recommend |
| [vllm-tuner](https://github.com/kryvokhyzha/vllm-tuner) | Optuna over `gpu_memory_utilization`, `max_num_seqs`, `max_num_batched_tokens` | the trial lifecycle, not the optimizer -- it is the supervisor's state machine |
| [llama.cpp fit-params](https://github.com/ggml-org/llama.cpp/tree/master/tools/fit-params) | proposes params, allocates, refines; prints fitted args to stdout | fitting belongs in a *library*; the CLI is a thin printer |

The seam: llama-swap answers "which process should be running," Easy-vLLM answers
"will it fit" (statically, in a browser), and **nothing joins them.** llama-swap's
config is a hand-written `cmd:` line per model -- the user still writes the
`vllm serve` invocation themselves, which is the two-hundred-flag problem Easy-vLLM
named and did not solve for anyone actually serving. untwisted computes the command
llama-swap makes you type.

`llama_params_fit()` is the closest prior art, and the difference is what makes
this hard: llama.cpp can iterate cheaply because ggml graph allocation is
computable for a given `-ngl`/`-c` without running the model. vLLM has no such
path. Its profiler runs a real forward pass, so **every candidate costs a whole
process launch** (see the leak below -- an engine start cannot be amortized by
reusing a process), and the profiler is least reliable exactly at the margin being
fitted against. That makes pre-launch shortlisting and result caching load-bearing
rather than nice.
