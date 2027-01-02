# KV cache formats: quality, capacity and speed, measured here

*What each KV format costs, so the ladder a fit climbs (`requirements.KV_DTYPES`) and the
constants it is priced by (`facts.KV_DTYPE_BYTES`, `facts.kv_decode_time`) rest on
measurements of this appliance's questions. The instruments are `vllm_untwisted.kvbench`;
the history before them -- quality only, Qwen3-4B, 2026-12-16/17 -- is the plugin's
docs/kv-formats.md, and its conclusions stand unless something here says otherwise. Open
work: `kv-bench` in [TODO.md](../TODO.md).*

## Instruments

One cell is one engine start under the interpreter of the stack being measured
(`kvbench/runner.py`), so a release, the fork and a PR's branch are measured the same way.

- **Quality**: many-shot GSM8K (5/42/175 shots, ~0.7K/8K/33K) and 16 same-key needles at 8K
  and 32K, the plugin's two instruments, item for item. Greedy and eager, paired by exact
  McNemar against `auto` on the same stack. **The schedule is pinned**: `max_num_seqs` per
  instrument is what a 16-bit cache holds, so every format runs the same batches. Left to the
  scheduler, a format of a different size runs different batches, and batch shape alone flips
  greedy outputs -- a confound in every cell of the plugin's grid.
- **Capacity**: KV tokens at a fixed budget, split into tokens per GiB of cache (the format's
  bytes) and GiB of cache (what the backend leaves it), with 8 sequences configured, as the
  appliance configures; then one sequence prefilled to the context limit, and what the device
  held against the budget.
- **Speed**: prefill throughput and decode time a step at depth, one sequence and four, CUDA
  graphs on.
- **KL from 16-bit** (`kld-24k`): eight 24K-token windows of wikitext prefilled, and vLLM's
  top-16 prompt logprobs read at every 8th position past 2048 -- 21,000 positions with
  context behind them -- against `auto`'s on the same stack: KL over `auto`'s top 16 and a
  tail bucket, the change in the actual token's NLL, and how often the top token is the same.
  Prefix caching off, so each format prefills itself. The task instruments saturate near the
  top of the ladder; this does not, and it resolves formats they cannot tell apart. Logprobs
  go beside the cell as `<cell>.npz`.

**vLLM's own formats are measured on 0.35 (the fork) as well as on the manifold branch's
0.30** (the `reference` plan). Capacity, speed and quality agree between the two for every one
of them but turboquant, which the fork changed (its slabbed prefill, the grouped decode
kernel): read tq4 from 0.35, and everything else from either.

**Stacks pair with themselves only.** `auto` on the manifold branch (0.30) against `auto` on
0.35 disagrees on 3, 0 and 13 of 500 GSM8K items at the three contexts.

## Capacity

Qwen3-4B bf16, one RTX 5060 Ti (16 GiB), vLLM 0.30 (vllm#72859's branch), budget 0.95,
context 16K, 8 sequences:

| | backend | tokens, x auto | per GiB of cache | cache GiB | `facts` assumes |
|---|---|---|---|---|---|
| fp8 | FlashInfer | 1.69 | 2.00 | 4.64 | 2.00 |
| int8 per token-head | Triton | 1.94 | 1.94 | 5.48 | -- |
| turboquant_4bit_nc | TurboQuant (+FA on 4 layers) | 2.89 | 2.91 | 5.45 | 3.33 |
| nvfp4 | FlashInfer | 3.01 | 3.55 | 4.64 | 2.50 |
| manifold_4b4b | ManifoldKV | 3.61 | 3.66 | 5.41 | -- |
| manifold_s4d_2b2b | ManifoldKV | 6.65 | 6.74 | 5.41 | -- |

(`auto`: 39,936 tokens in 5.48 GiB.)

- **FlashInfer keeps 0.84 GiB out of the cache** on this card, for fp8 and nvfp4 alike, so at
  this budget fp8 holds 1.69x where its bytes say 2.00 -- and int8, on Triton, holds 15% more
  than fp8 in the same bytes a token. The fit prices FlashInfer's workspaces apart
  (`fit.backend_costs`), so `facts` carries the per-token figures only (2026-12-29).
- **turboquant's boundary layers are a fixed cost per model, not a ratio.** Four of Qwen3-4B's
  36 layers native make 2.91x of a nominal 3.82x; on Ornith-1.5-9B, a hybrid, the fork keeps
  none native and it holds 3.34x. `facts` now prices the layers apart (`protected_layers`),
  and with Q/K rebalancing there are none ("Boundary layers").
- **nvfp4 is its nominal size** (3.55x a GiB, 0.5625 bytes an element), where `facts` had 0.8
  -- from tokens at a budget, FlashInfer's workspace in it. It carries 0.5625 now. The start
  that held less than fp8 (`system-knowledge` in TODO) is not explained by this: on these two
  models it holds more.
- **ManifoldKV costs little outside its blocks here**: its cache gets 0.07 GiB less than
  `auto`'s at 8 sequences, 0.14 at 256 (its per-sequence sinks and tails). Its bf16 dequantization scratch is sized to the
  context (`_get_scratch_kv`), which a full-length prefill did not push past the budget at 16K.

**On 0.35 (the fork)** the same budget gives `auto` more room (5.84 GiB, 42,496 tokens), and
tq4 holds **2.72x** `auto`'s -- its cache 0.39 GiB smaller than `auto`'s, presumably its slabbed
prefill's workspace. Every other ratio is 0.30's within 0.01. On Ornith-1.5-9B tq4 holds 3.41x.

**nvfp4 overran its budget on Ornith-1.5-9B at 128K on 0.30**: 15.00 GiB held after a
full-length prefill against 13.98 allowed, where every other format stayed 0.2-0.4 under. **Not
on 0.35** (13.20 held, 0.78 under), whose budget is a hard cap on the process (the fork's
`capability.hard_budget`).

## Speed

Qwen3-4B bf16, vLLM 0.30, one RTX 5060 Ti, CUDA graphs on; decode time a step against fp8's,
one sequence after a cached prefix, and prefill against `auto`'s:

| | decode 4K | 16K | 32K | prefill 32K |
|---|---|---|---|---|
| auto | 1.05 | 1.13 | 1.23 | 1.00 |
| fp8 | 21.2 ms | 23.5 ms | 26.4 ms | 1.05 |
| nvfp4 | 1.00 | 0.97 | 0.94 | 1.02 |
| int8 per token-head | 1.01 | 1.03 | 1.05 | **0.58** |
| manifold_4b4b | 1.04 | 1.06 | 1.09 | 1.03 |
| manifold_s4d_2b2b | 1.05 | 1.07 | 1.10 | 1.02 |
| turboquant_4bit_nc | 1.21 | 1.67 | **2.17** | 1.02 |

- **ManifoldKV decodes within 10% of fp8 to 32K**, at 4 bits and 2 alike, where tq4 on 0.30
  is twice fp8's time. **On 0.35 tq4 is 1.06 / 1.11 / 1.17** (the fork's grouped decode kernel,
  vllm#68834), and 0.95x `auto` with 4 sequences at 4K against 0.30's 0.73: about the 1.25
  `facts.kv_decode_time` assumes. Every other format's 0.35 figures are its 0.30 ones within
  noise.
- **int8's cost is prefill**: Triton prefills at 0.58x `auto` at 32K (0.84x at 4K), where every
  other format is within 5%. Decode is fp8's.
- nvfp4 is the fastest at depth, as before.

Ornith-1.5-9B 4.00bpw (8 of 32 layers attention, head_dim 256), same card and stack, decode
against fp8 at 4K / 32K / 128K: manifold_4b4b 0.96 / 1.17 / 1.07, **manifold_s4d_2b2b 0.99 /
1.48 / 1.55**, tq4 1.17 / 1.51 / 2.02, nvfp4 0.94 / 0.97 / 0.91, int8 1.00 / 1.01 / 1.06.
Prefill is within 1% of `auto` for every format but int8 (0.76 at 128K) and the FlashInfer pair
(0.91-0.93).

- **tq4 on 0.35: 1.14 / 1.28 / 1.32**, against 0.30's 2.02 at 128K, and 0.77x `auto` with 4
  sequences at 32K. manifold_4b4b (0.30) is still quicker at depth, 1.07 at 128K.
- **At head_dim 256 the 2-bit kernel is the slower one**: 4b4b holds fp8's pace to 128K,
  s4d_2b2b does not, and with 4 sequences it falls to tq4's rate (0.58x `auto` at 32K). Its
  capacity is bought with decode here, which it was not on Qwen3-4B.
- **Not the S4D codebook: 2-bit itself.** Plain `manifold_2b2b` (scalar Lloyd-Max codes, same
  2.00 bits, same capacity) is 0.98 / 1.45 / 1.45 on Ornith and 0.61x `auto` with 4 sequences
  at 32K, against s4d's 1.55 and 0.58 -- within noise of it. On Qwen3-4B it is fp8's pace
  (1.01 at 32K, s4d 1.10). Its GSM8K cost at 0.7K is s4d's (-6.6 against -6.2).
- **Single cells are noisy by about a millisecond a step** (fp8 15.2 ms at 4K, 14.5 at 16K;
  `auto` faster than fp8 with 4 sequences at 4K): read differences under ~10% as unresolved.

## Quality

Qwen3-4B bf16, change against `auto` on the same stack (lost/gained), pinned schedule, eager
unless marked. GSM8K is 500 items, needles 1600 paired outcomes. vLLM's formats on 0.30
(the manifold branch) and on 0.35 (the fork) agree **item for item** for `auto`, fp8 and
nvfp4 on every instrument both ran -- a pinned schedule makes a stack's unchanged kernels
reproduce exactly -- so their 0.30 quality figures stand; turboquant's differ (the fork
changed it), and its 0.35 figures are the ones to read.

| | GSM8K 0.7K | 8K | 33K | needles 8K | needles 32K | 32K, CUDA graphs |
|---|---|---|---|---|---|---|
| `auto` | 88.2% | 90.4% | 87.6% | 97.5% | 87.4% | 87.5% |
| fp8 | +0.2 | **-3.4** | -0.6 | -0.3 | **+2.2** | |
| int8 per token-head | -1.2 | -0.6 | +1.0 | +0.1 | +0.2 | |
| tq4 (0.35) | **-3.0** | | | | +0.1 | |
| nvfp4 | **-3.6** | **-4.4** | **-4.2** | **-2.6** | **-6.9** (205/95) | |
| manifold_4b4b | 0.0 | -0.4 | -0.2 | +0.3 | +0.7 | **+1.5** (42/66) |
| manifold_s4d_2b2b | **-6.2** | **-5.0** | **-4.4** | -0.3 | -1.4 | **-4.1** (167/101) |
| manifold_2b2b | **-6.6** | | | **-2.3** | **-2.2** | **-5.7** (193/102) |

- **manifold_4b4b is bf16's equal everywhere**, eager and served, at 3.6x the tokens.
- **2-bit as served loses retrieval.** Eager, s4d_2b2b held 32K needles within 1.4; with CUDA
  graphs, how it would serve, it loses 4.1 -- graphs against eager on the same items: s4d
  -2.6 (125/84, p=0.006), plain 2b2b -3.4 (p=3e-4), `auto` +0.1 (20/22), 4b4b +0.9. Its graph
  path is less exact than its eager one, and only at 2 bits. At 6.65x the tokens it is
  nvfp4's retrieval cost at twice nvfp4's capacity, with -4 to -6 on GSM8K at every context.
- **nvfp4 is the format that loses retrieval**, more with depth, as in the plugin's grid.
- **int8 is never distinguishable from `auto`**; fp8 once is (GSM8K 8K, -3.4).
- **Ornith-1.5-9B (4.00bpw, 8 of 32 layers attention) does not separate at 32K**: `auto`
  97.3%, every format within 1 point of it (nvfp4 -0.3, s4d_2b2b -0.9, 4b4b +0.3; none
  distinguishable). Asked through its chat template with thinking off -- completing "Answer:"
  it opened a think block the completion form's stop ended at once, scoring 0 in every format.
  Either a hybrid's few attention layers make it robust to KV quantization or the instrument
  saturates on it; 128K, or more needles, would tell.
- Plain 2b2b is s4d's quality or a little worse; its only gain is a few percent of decode at
  head_dim 256 (Speed).

## ManifoldKV as a plugin

Its author published the backend as an out-of-tree vLLM plugin (riceharvest/manifold-kv,
c7664d6) in answer to the questions here: dtypes, backends, platform routing and its Q/K
preconditioning registered through `vllm.general_plugins` on an unpatched vLLM. Measured on the
fork's 0.35 with the plugin added and nothing else (an overlay venv; plan `mkvplug`, stack
`mkv035`), Qwen3-4B bf16, against `auto` on the same stack:

| | GSM8K 0.7K | needles 32K, CUDA graphs | tokens at 0.95, 16K | decode at 32K, against fp8 |
|---|---|---|---|---|
| manifold_4b4b | -1.6 (17/9) | +1.3 (67/87) | 3.57x | 1.01 |
| manifold_s4d_2b2b | **-53.8** | **-33.8** | 6.57x | 1.10 |
| manifold_2b2b | **-61.6** | **-39.1** | 6.57x | 1.01 |

- **It touches nothing else**: `auto` with the plugin installed matches `auto` without it on
  all 500 GSM8K items.
- **4b4b carries over whole** -- the PR branch's quality, capacity and speed, decode now at
  fp8's pace at depth -- with no vLLM patch.
- **2-bit collapses.** The fork has no `extra_blocks_per_req`, so the plugin takes its fallback
  for every request -- recent tokens quantized as stored, no BlockPool tail to hold them -- and
  4b4b tolerates that where 2-bit does not. Not prefix caching (off: 39%) nor batching (one
  sequence: 42%). The PR branch's 2-bit loss under CUDA graphs, where its store path also
  changes (Open questions), is likely the same effect at a smaller scale: 2-bit quality
  depends on the store path, 4-bit's does not. For the author; 2-bit would need the tail --
  the PR's core patch carried in the fork, or a fallback that holds the recent tokens.

**Its author's fixes** (riceharvest/manifold-kv 3196d3e, 2026-12-30: a 64-token bf16 tail
ring with an online DC flush where vLLM has no `extra_blocks_per_req`, and a store-kernel race,
NaN guards and sink-map sizing besides), stack `mkv2`, same plan:

| | GSM8K 0.7K | needles 32K, CUDA graphs | tokens at 0.95, 16K |
|---|---|---|---|
| manifold_4b4b | +0.4 (10/12) | +0.8 (52/65) | 140,416 (was 151,616) |
| manifold_s4d_2b2b | **-5.2** (43/17) | **-4.6** (162/89) | 258,688 (was 279,360) |
| manifold_2b2b | **-5.0** (46/21) | **-4.3** (172/104) | 258,688 |

- **The 2-bit collapse is fixed**: back to the PR branch's GSM8K cost (-6.2, -6.6 there), and
  its graphs needles (-4.1, -5.7 there). Whether 2-bit still loses more under graphs than eager
  -- the PR branch's -1.4 and -2.2 eager -- is not measured on the plugin.
- **It costs 7.4% of every preset's tokens**: the cache gets 5.27 GiB where it got 5.70. The tail
  ring is half of it (off, `VLLM_MANIFOLD_LOCAL_TAIL=0`: 146,048 tokens, 5.48 GiB); the other
  0.22 GiB is not accounted for here. 4b4b, which did not need the ring, pays it too. So the
  ladder stays on c7664d6 until the ring is confined to what needs it.

**Through its author's next commits, to the pin** (stacks `mkv3`-`mkv5`; Qwen3-4B, against
c7664d6 where paired):

| | 71801e4 | 764632b | a00f55d |
|---|---|---|---|
| 4b4b tokens at budget | 153,536 | 151,616 | **151,616** (c7664d6 151,616) |
| 4b4b decode 4K / 16K / 32K | 22.0 / 24.3 / 27.4 ms | 22.0 / 25.3 / 29.6 | **21.6 / 23.8 / 26.6** (c7664d6 21.9 / 24.0 / 26.8) |
| 4b4b prefill 16K / 32K | 1,957 / 935 tok/s | 3,600 / 2,542 | **3,536 / 2,513** (c7664d6 3,675 / 2,627) |
| 4b4b at gpu_memory_utilization 1.0 | runs | **OOM** in prefill | **runs** |
| 4b4b needles 32K, graphs, against c7664d6 | | +0.06 (68/69) | **-0.4** (74/67, p=0.61) |
| s4d_2b2b needles 32K, graphs, against bf16 | -1.9 | -2.8 | |
| gemma-4-12B, no flag | refused | **routes to ManifoldKV**, GSM8K 98% | |

- 71801e4's zero-scratch prefill was 2-3x slower at depth, and its scratch alternative did not
  reserve its slab (OOM); 764632b restored bounded-slab FA2 prefill, reserved during
  profile_run, but left a 64 MiB 4b4b prefill transient unreserved; a00f55d reserves it.
- 4b4b's GSM8K 0.7K reads -2.0 against c7664d6 on the same items on 764632b and a00f55d alike
  (19/9, p=0.09): not significant, and its retrieval is c7664d6's.
- Gemma 4: the plugin now routes `manifold_*` past vLLM's forced Triton itself, so the fork's
  hook change ("Gemma 4") is not needed for it.

**Pinned at a00f55d** (2026-12-31), in `~/.venv` and the serve image's `MANIFOLD_KV_COMMIT`;
since 2027-01-01 at GigaKV 111e179 ("GigaKV"), the types named `giga_*`.

**Adopted: 4b4b** (2026-12-29). The plugin is in the engines' environment, pinned to a commit
measured here (the serve image's `GIGAKV_COMMIT`, recorded in its manifest), and
`manifold_4b4b` is on the ladder (`requirements.KV_DTYPES`) tied with fp8 on precision (2026-12-30):
level with it on every instrument here, so the next priority -- context, speed -- decides
between them, which 4b4b's 3.6x usually wins; below 16-bit, the unquantized reference, which
two models' evidence does not reach.
Offered only where the engines have the plugin (`requirements.PLUGIN_KV`), with any speculator
since 111e179 ("GigaKV"); 0.547 bytes an element, decode 1.05x fp8's.
Joined by 5b5b and 2b2b on a00f55d (next section).

## ManifoldKV's presets, and KL from 16-bit

Which of the plugin's other presets join the ladder, and where (stack `mkv5`, a00f55d; plan
`mkvladder` for the task instruments, `kld` for KL). On Qwen3-4B bf16, against `auto` on the
same stack -- GSM8K 0.7K, needles at 32K under CUDA graphs, tokens at the capacity budget,
decode a step at 32K:

| | GSM8K | needles | tokens | x 16-bit | decode |
|---|---|---|---|---|---|
| 5b5b_fp16 | -0.2 | +0.9 | 123,392 | 2.98x | 28.9 ms |
| 5b4b_fp16 | -0.2 | +0.7 | 136,064 | | 29.3 |
| 4b4b | **-3.6** (27/9) | +0.8 | 151,616 | 3.66x | 26.6 |
| 4b3b | -2.0 | **+1.6** | 171,200 | | 29.1 |
| 4b_s4d2b | -0.8 | +0.9 | 191,744 | | 33.9 |
| 4b2b | -2.4 | +1.5 | 191,744 | | 31.1 |
| 3b3b | **-4.4** | -1.7 | 196,608 | | 29.3 |
| 3b2b | -2.2 | -0.8 | 225,088 | | 31.7 |
| s4d_2b2b | **-5.6** | | 272,448 | | 31.9 |
| 2b2b | **-6.8** | | 272,448 | 6.73x | 27.1 |

- **The 1-bit presets do not serve**: vLLM's `CacheConfig` refuses them (1b1b, 2b1b).
- **Needles cannot separate the 4-bit-K presets**, and 500 GSM8K items barely can -- hence KL.
- **Only 4b4b and 2b2b have fast decode paths**; every other preset costs 9-27% of decode at
  32K against them, s4d most. Prefill is the same for all (2,510-2,570 tok/s at 32K).
- **4b4b reads -3.6 on GSM8K on a00f55d** (p=0.004), where c7664d6 read -1.6 and the PR branch
  0.0, though its KL, needles and top-1 agreement are where its bits put it. For the author.

KL from 16-bit (x1e-3, with its spread over the eight windows), two models -- Qwen3-4B bf16,
whose layer-0 K has an outlier channel (the k_norm gain spread 22.6, Boundary layers), and
Ornith-1.5-9B at 4.00bpw EXL3, a real catalog quant, hybrid with 8 attention layers of 32:

| | Qwen3-4B | dNLL | Ornith | dNLL |
|---|---|---|---|---|
| `auto` on another kernel (floor) | 0.79 | +0.8 | 0.88-0.97 | +0.5 |
| manifold_5b4b_fp16 | 1.23 | +0.8 | 2.64 | +2.7 |
| manifold_5b5b_fp16 | 1.45 | +0.6 | 1.75 | -0.2 |
| manifold_4b4b | 1.95 | -0.7 | 3.28 | +2.7 |
| manifold_4b3b | 2.57 | +3.6 | 5.65 | +0.7 |
| int8_per_token_head | 2.89 | +1.2 | **1.11** | +0.9 |
| manifold_3b3b | 5.76 | +6.6 | 7.27 | +0.6 |
| manifold_4b_s4d2b | 5.81 | +10.6 | 14.69 | +7.6 |
| turboquant_4bit_nc | 6.22 | +9.1 | 6.85 | -9.0 |
| manifold_4b2b | 7.01 | +13.7 | 15.85 | +2.7 |
| manifold_3b2b | 9.94 | +16.2 | 18.33 | +5.8 |
| fp8 | **12.45** | -10.2 | 3.62 | +3.6 |
| fp8, Q/K rebalanced | 11.09 | +2.5 | 3.76 | +4.5 |
| fp8 on Triton | 20.16 | -4.5 | 4.74 | +4.3 |
| manifold_s4d_2b2b | 20.37 | +18.5 | 21.52 | +7.9 |
| manifold_2b2b | 25.59 | +26.3 | 23.65 | +5.2 |
| nvfp4 | **50.27** | +41.4 | 9.87 | +4.8 |
| nvfp4, Q/K rebalanced | 46.29 | +20.4 | 12.13 | +1.2 |

- **The floor is real and not zero**: `auto` on FlashInfer against `auto` on Triton differ by
  ~0.8e-3 -- kernel arithmetic alone. 5b5b is about twice it, so near 16-bit but not 16-bit.
- **The ordering holds across the two models but for the formats an outlier hurts.** fp8 and
  nvfp4 move furthest: fp8 3.4x and nvfp4 5x worse on Qwen3-4B than on Ornith, where no
  ManifoldKV preset or turboquant -- which rotate or normalize K before quantizing -- differs
  by more than 2.5x either way, and int8, scaled per token and head, 2.6x (fp8 and nvfp4 scale
  per tensor or per 16-element block). int8 sits at the floor on Ornith.
- **fp8's negative dNLL on Qwen3-4B is the outlier**: rebalancing Q/K removes it (-10.2 to
  +2.5) and shaves KL by a tenth -- the error is the outlier's, but the rebalancing cannot buy
  back much of it. nvfp4 likewise: its dNLL halves, its KL barely moves.
- **Asymmetric and s4d presets fall apart on Ornith** (4b2b 15.9, s4d 14.7, against 4b4b 3.3):
  2-bit V costs more there than its K bits buy; the 3-bit presets sit between rungs.

**The ladder from it** (`requirements.KV_DTYPES`, `PRECISION`; 2026-12-31): `auto`; 5b5b;
fp8 = int8 = 4b4b; turboquant; nvfp4; 2b2b. Precision only -- a fit whose first priority is
speed or context reorders by the facts (`KV_DTYPE_BYTES`: 5b5b 0.672, int8 1.031, 2b2b
0.297 bytes an element; decode against fp8 1.09, 1.05, 1.03; int8's real cost, Triton's
prefill at 0.58x 16-bit's at 32K, is not priced). Not the 3-bit, asymmetric or s4d presets:
too little between rungs to be worth a fit's trial points, when a fit has context, sequences
and weights to trade as well (the user's call), and the asymmetric ones lose on Ornith what
they gain on Qwen. fp8 keeps its tie despite Qwen3-4B: on a model without an outlier it is
4b4b's equal, and what an outlier costs is a property of the model (TODO `kv-outliers`).
5b5b and 2b2b are plugin-gated, and take a speculator, as 4b4b does (since 111e179).

**Data**: the cells are in data/kv-formats/ as `mkv5__*`; the `.npz` logprobs they were read
from are not (74 MB) -- KL is regenerated by `run kld`, which writes them.

## ManifoldKV under speculation

Whether ManifoldKV may serve beside a speculator (a00f55d, 2026-12-31): every catalogue
speculator of seven models with single-slot fits, through `untwisted spec-sweep` on the
appliance -- 0 and 8K of context filled, 1 and 4 streams -- with fp8 as the numerics control.
Correctness is the sweep's `same`, how much of each greedy reply matches the plain start's
before they first differ: speculation is lossless, so only numerics move it, and turboquant's
fault read 0.0 at 0.97 acceptance.

- **Correct under every speculator that starts**, all three presets: acceptance at fp8's, and
  `same` within fp8's range (0.001-0.18; 2b2b reads lowest, 0.002-0.03).
- **MTP starts as rendered and keeps the capacity**: KV tokens beside the head against fp8's,
  Qwen3.5-2B 428,504 / 256,682, Ornith-1.5-9B 341,543 / 240,459, Qwen3.8-27B 83,285 / 59,886
  (1.39-1.67x); speedup a few points below fp8's at 4 streams.
- **A drafter with non-causal attention** (DFlash; some DSpark) does not start: ManifoldKV's
  backend refuses it, and the drafter inherits the target's dtype. With its own KV set apart
  it starts and is correct -- at `auto`; at fp8 only on Triton as well, since FlashInfer's
  metadata builder reads the engine's dtype for the drafter's layers (`Unrecognized dtype:
  manifold_4b4b`).
- **And then capacity depends on the model**, KV tokens with the drafter:

| | fp8 target | 4b4b, drafter `auto` | 4b4b, drafter fp8 on Triton |
|---|---|---|---|
| MiniCPM5-2B (dense), DSpark | 143,360 | **272,384** | |
| LFM3-1.7B (short-conv hybrid), DSpark | 278,735 | 174,372 | **350,305** |
| Qwen3.5-2B (GDN hybrid), DFlash | 130,441 | 40,090 | 40,264 |
| Ornith-1.5-9B (GDN hybrid), DFlash | 68,769 | 19,756 | 19,911 |
| Qwen3.8-27B (GDN hybrid), DFlash | (no room) | 16K needs 9.73 GiB | 9.73 GiB |

  On the GDN hybrids the drafter's dtype changes nothing: something else sets the unified page
  size there -- ManifoldKV's block alignment, likely. For its author.
- **Qwen3.8-27B's MTP loses later draft positions under ManifoldKV at every width**: third
  position 0.03-0.06 for 5b5b, 4b4b and 2b2b alike, against fp8's 0.09-0.16 and nvfp4's
  0.06-0.09 (acceptance 1.78-2.01 against ~2.0); speedup 1.07-1.33x against fp8's 1.14-1.44x.
  Not quantization error, then -- 5b5b, nearest 16-bit, loses as much as 2b2b -- and not seen on
  Ornith or Qwen3.5-2B, where every width is fp8's equal. For its author.
- **Qwen3.5-2B's DFlash collapses at depth with its drafter at `auto` under ManifoldKV**
  (acceptance 1.30 at 8K filled, 1.84 at none), and in no other pairing: fp8 target with the
  drafter at `auto` 1.83 (twice), 16-bit 1.77, 4b4b with the drafter at fp8 on Triton 1.85.
  Ornith's does not. For its author.
- **Gemma 4 with ManifoldKV does not start under `vllm serve`**, speculator or none: the
  plugin's Gemma hook sets `attention_config.backend` to the enum member it registers at
  run time, and the spawned engine core unpickles the config before plugins load
  (`'manifold_kv.vllm_attn_backend.Manifold4B4BBackend' is not a valid AttentionBackendEnum`).
  kvbench runs in one process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`), so it served there. A fit
  learns the type refused and moves on. For its author.

**Adopted then: ManifoldKV with MTP only** (the user, 2027-01-01; lifted with 111e179, "GigaKV"):
a useful number of models, nothing new to render, and the capacity kept. A separate drafter
would need its own dtype and backend rendered, and pays only where the model's layers let it
-- 1.9x fp8's tokens on a dense model, 0.3x on a GDN hybrid -- which the estimate cannot yet
tell apart.

Results: [data/kv-formats/spec-sweep/](data/kv-formats/spec-sweep/), a sweep's results a file,
named `<model>__<kv>__<pass>`, and each start's KV tokens from its log in `kv-tokens.json`.

## GigaKV: d2d4f61, and the rename

Its author's answer to "ManifoldKV under speculation" (riceharvest/manifold-kv d2d4f61,
2027-01-01): the 4b4b GSM8K loss traced to three bugs (P=16 anchor-page DC state never reset
on partial prefill or decode, decode and verify rotations downgraded to bf16, a dual-band DC
attached unasked), the Gemma 4 hook replaced by an allowlisted enum unpickler, the hybrid page
alignment capped, the spec-decode tail ring replaced, and FlashInfer fed each drafter group its
own dtype. Then the project was renamed GigaKV (riceharvest/gigakv) for a name collision, with
a `manifold_kv` shim. Stack `mkv6` is d2d4f61 in the overlay venv, against `mkv5` (a00f55d);
Qwen3-4B bf16 unless marked:

| | a00f55d | d2d4f61 |
|---|---|---|
| 4b4b GSM8K 0.7K, against bf16 | **-3.6** (27/9) | -2.2 (23/12, p=0.09) |
| 4b4b needles 32K, graphs | 88.3% | 87.6% |
| 4b4b KL x1e-3, Qwen3-4B / Ornith | 1.95 / 3.28 | 1.91 / 3.18 |
| 5b5b KL, Qwen3-4B / Ornith | 1.45 / 1.75 | **1.08** / 1.99 |
| 2b2b needles 32K, graphs | 82.6% | **79.0%** (138/81, p~1e-4) |
| s4d_2b2b needles 32K, graphs | 85.1% | 85.3% |
| tokens 4b4b / 2b2b | 151,616 / 272,448 | 151,616 / 268,992 |
| decode at 32K 4b4b / 2b2b / 5b5b | 26.6 / 27.1 / 28.9 ms | 26.9 / 27.6 / 29.3 ms |

The spec grid again (`d2__*` in data/kv-formats/spec-sweep/), against a00f55d's and fp8's:

- **Gemma 4 starts under `vllm serve`** (gemma-4-12B 201,565 tokens, fp8 157,062).
- **Qwen3.8-27B's MTP is fp8's equal again** at every width: third position 0.06-0.13, speedup
  1.09-1.39x; MTP keeps 1.4-1.9x fp8's tokens on every model.
- **A separate drafter on a GDN hybrid now costs nothing -- and gains nothing**: DFlash on
  Qwen3.5-2B 129,225-131,072 tokens at any width, fp8 130,441; on Ornith 61,701-68,769, fp8
  68,769. DFlash starts as rendered (its drafter defaults to `auto`), an fp8 drafter on
  FlashInfer, and Qwen3.5-2B's collapse at depth is gone (1.67-1.98). A causal DSpark drafter
  is the one that gains: Qwen3.5-2B 221,866-258,147 tokens, fp8 138,960. On Gemma, DFlash
  holds less than on fp8 (64-66K, fp8 92K).
- **Open, for its author**: 2b2b's needles above; Gemma's draft assistant, which shares its
  target's KV and so passes `key=None` (`vllm_attn_backend.py:4317`); non-causal DSpark
  drafters (MiniCPM5-2B, LFM3), which find no backend, the `auto` default being DFlash's alone.

**GigaKV's head (012eae6, stack `giga1`) is not taken.** Its `giga_*` dtypes came with
025e862, which also moved 4- and 5-bit to new FP8-E4M3 codebooks. Against d2d4f61: 4b4b's
GSM8K level with bf16 (+0.6; 25 gained, 11 lost against d2d4f61), 2b2b's needles 81.6%, 5b5b
identical item for item, MTP and Gemma as d2d4f61 -- but **4b4b decodes 12-22% slower at depth**
(30.0 ms a step at 32K, 69 tok/s at 4 sequences, against 26.9 and 89), as slow as 5b5b, and
2b2b 7%. 4b4b's case is the balance of speed, quality and density, and 5b5b is the quality
rung: 4b4b at 5b5b's speed loses its place beside it (the user, 2027-01-01). For its author.

**Pinned briefly at GigaKV 23a5bef** (2027-01-01): the rename of d2d4f61 and nothing else --
every module equal to d2d4f61's but for the name, and GSM8K item for item, capacity and speed as
`mkv6` (stack `g0`) -- its dtypes still `manifold_*`.

**Then 111e179** (stack `giga2`; the same day), its author's answer to the above: 025e862 had
dropped FP8-MMA's `m_act >= 32` dispatch gate and forced `num_stages=3` on sm_120, sending
small-batch 4-bit decode to the heavier FP8-MMA kernel -- not the codebook -- so the gate is
back; 2b2b's partial DC threshold raised and its outlier filter restored; KV-sharing layers
(Gemma's assistant) guarded; and non-causal attention served by GigaKV itself, so a drafter
shares its target's cache. Qwen3-4B, against d2d4f61 and 012eae6:

| | 111e179 | d2d4f61 | 012eae6 |
|---|---|---|---|
| 4b4b GSM8K 0.7K, against bf16 | -0.8 | -2.2 | +0.6 |
| 4b4b needles 32K, graphs | **89.8%** | 87.6% | 88.3% |
| 4b4b decode at 32K, 1 / 4 sequences | **27.0 ms / 89 tok/s** | 26.9 / 89 | 30.0 / 69 |
| 5b5b needles 32K, graphs | 87.3% (28/48 against d2d4f61, p~0.03) | 88.5% | 88.5% |
| 2b2b needles 32K, graphs | **82.4%** | 79.0% | 81.6% |
| 2b2b decode at 32K | 27.5 ms | 27.6 | 29.6 |

KL, capacity and prefill are d2d4f61's throughout. 4b4b's needles gain on d2d4f61 (99 gained,
64 lost, p~0.008); 5b5b's slip 1.2 points, still bf16's level. Every speculator of every
model starts as rendered -- Gemma's assistant, DFlash and DSpark with no dtype set apart --
correct, and beside more cache than fp8's (`g2__*` in data/kv-formats/spec-sweep/):

| KV tokens beside the drafter | giga_4b4b | fp8 |
|---|---|---|
| Qwen3.5-2B DFlash / DSpark | 216,112 / 227,919 | 130,441 / 138,960 |
| Ornith-1.5-9B DFlash | 93,168 | 68,769 |
| gemma-4-12B DFlash / assistant | 115,961 / 168,103 | 92,392 / 136,661 |
| gemma-4-26B DFlash / assistant | 112,745 / 164,038 | 61,601 / 117,792 |
| MiniCPM5-2B DSpark | 352,000 | 143,360 |
| LFM3-1.7B DSpark | 647,655 | 278,735 |
| Qwen3.8-27B DFlash | 22,118 (1.79-2.78x) | does not fit |

**Pinned at GigaKV 111e179** (2027-01-01), in `~/.venv` and the serve image's `GIGAKV_COMMIT`:
the types are `giga_*` (`requirements.KV_DTYPES`), what was stored as `manifold_*` read under
the new names (`requirements.LEGACY_KV`), and GigaKV renders with any speculator (the user,
2027-01-01). 2b2b is kept for its size: nothing else is that small.

## Gemma 4: a KV cache Triton cannot read

Where FA4 is unavailable -- every consumer card -- vLLM's Gemma 4 hook
(`Gemma4Config.verify_and_update_config`) names one backend for the whole model to cope with
its head sizes (256 sliding, 512 full): Triton, for every KV type but nvfp4, which upstream
special-cased to FlashInfer (vllm#47547) because Triton cannot read it. So ManifoldKV and
turboquant are refused there. Measured on gemma-4-12B EXL3 5.00bpw (2026-12-30):

- **Naming a backend is not the fix.** `--attention-backend` applies to every layer: it serves
  ManifoldKV (no native layers) -- on its author's newer commits 97% on 100 GSM8K items, as
  16-bit's -- but not turboquant, whose 16-bit layers (sliding, boundary) its backend refuses.
- **The general fix is the hook's**: force Triton only where
  `TritonAttentionBackend.supports_kv_cache_dtype` says it reads the cache, and otherwise name
  nothing, so selection goes layer by layer. Tried: gemma-4-12B on turboquant came out 40
  sliding layers on FlashAttention, 7 full on TurboQuant, the one native boundary layer (512)
  on FlashInfer. Not applied yet, because of what comes after it:
- **FlashAttention's varlen kernel takes head size 256 at most**, and two backends call it on
  512-wide layers: turboquant's own prefill, and ManifoldKV c7664d6's continuation prefill.
  Past selection both crash at their first prefill -- worse for a fit than a refusal at start.
  ManifoldKV's later commits prefill without it and route `manifold_*` past the forced Triton
  in the plugin, so ManifoldKV needs no hook change (pinned a00f55d). turboquant on Gemma 4 is
  left there (2026-12-30): with nvfp4 and ManifoldKV, one more 4-bit format is not worth the
  work.

## Boundary layers: one layer's K channel, visible in the weights

The plugin found that turboquant's boundary protection is layer 0 or nothing on Qwen3-4B
({0} recovers 79% of the effect at 4 bits, 96% at k3v4; the last two layers buy nothing; its
docs/turboquant-kv.md). Why layer 0, measured here on CPU (`k_norm` outputs, two prompts):

- **Not the sink tokens.** Layer 0's largest |K| is 258-284 at an ordinary position, and the
  median token's largest is ~200-234: every token carries it. Token 0 is each layer's largest
  in some middle layers (7, 9, 13, 16), but only 1.5-2.5x above the rest.
- **A channel, set by the weights.** Layer 0's `k_norm` gain peaks at 44 on channel 51 against
  a median of 1.95 -- max/median 22.6, where no other layer exceeds 7.5. RMS-normalized K times
  that gain is the ~200 on every token.

So for a QK-norm model the sensitive layer can be read from the checkpoint. Models without
QK-norm would need the channel found from activations (one calibration pass).

**And it can be removed there.** ManifoldKV needs no boundary layers because it rebalances each
RoPE pair between Q and K by `sqrt(k_gain / q_gain)`, clamped to [0.25, 4]
(`compute_postrope_cs_precond`): q.k unchanged, K's channels flattened before they are
quantized. Scaling a pair uniformly commutes with RoPE, so the same rebalancing folds into the
`q_norm`/`k_norm` weights at load, for any KV format, at no runtime cost (`runner.qk_balance`,
a cell's `qk_balance`). In fp32 transformers it leaves Qwen3-4B's logits as they were (largest
difference 0.00076 of 42.5, every argmax the same) and takes layer 0's largest K from 283 to
71; in vLLM, `auto` with it moves 13 GSM8K items and 27 needle outcomes, as little as eager
against graphs.

Qwen3-4B bf16, vLLM 0.35, change against `auto`. First draw: GSM8K 500 items and 32K needles
eager; replicate: GSM8K's whole test set (1319) and 32K needles on a fresh trial draw with CUDA
graphs on, as served:

| | GSM8K 500 | | GSM8K 1319 | | needles | | needles, replicate | |
|---|---|---|---|---|---|---|---|---|
| | served | rebal. | served | rebal. | served | rebal. | served | rebal. |
| fp8 | +0.2 | **-4.8** | +0.1 | **-2.7** | **+2.2** | **+1.8** | -0.4 | +1.0 |
| tq4, stock (0,1,34,35 native) | **-3.0** | **-5.0** | **-2.1** | | +0.1 | +1.5 | **-1.9** | |
| tq4, nothing native | **-10.4** | -2.2 | **-9.0** | **-1.0** | -0.3 | +1.2 | **-2.6** | **+0.4** |
| nvfp4 | **-3.6** | **-7.4** | **-2.4** | **-5.8** | **-6.9** | **-2.4** | **-5.2** | **-3.9** |

(`auto` rebalanced: 0.0 and +0.3, 40 and 41 outcomes moved -- the weights reach the engine
intact, eager and under graphs. Clamp 16 instead of 4 is no better anywhere.)

- **For turboquant it replaces the boundary layers, on every instrument.** Unprotected and
  rebalanced, tq4 beats stock protection: GSM8K 1319 -1.0 against -2.1, replicate needles +0.4
  against -1.9 (+2.3 paired, p=0.008), and **3.59x a 16-bit cache's tokens against 2.72x** at
  the same budget on 0.35 -- 32% more. Without the rebalancing, giving up protection costs 9
  points on GSM8K.
- **Not for nvfp4.** The first needle draw's +4.4 shrank to +1.3 (p=0.24) on a fresh draw with
  graphs on, and the whole GSM8K set has it cost 3.3 (p~1e-8). **Nor fp8**: -2.8 on GSM8K, needles
  unmoved. Both are FlashInfer's; what it does with rewritten weights is open ("Open questions").

**Adopted for turboquant** (2026-12-29): the fork rebalances at load when protection is given
up -- `--kv-cache-dtype-skip-layers boundary:0` with no layer index listed
(`turboquant/qk_balance.py`, `CacheConfig.kv_qk_balance`) -- and the appliance renders exactly
that for a model with QK-norm on a stack that has it (`probe.QK_BALANCE`,
`facts.qk_balanceable`, `render.UNPROTECTED`). A model with sliding layers has them listed
native besides (`sliding_window`, `render.NATIVE_SLIDING`), which turboquant needs whether or
not it rebalances -- it cannot serve a sliding window; verified on Laguna and Muse-Glimmer --
and which render had never asked for, so turboquant had no working start on either. With it,
Laguna (QK-norm) gets `sliding_window boundary:0`, Muse-Glimmer (none) `sliding_window` and
its stock protection.

**On a sliding-window model: neutral in quality, and the difference between losing capacity
and gaining it.** Laguna-XS-2.1 3.00bpw (40 layers, three sliding to a full one, window 512;
QK-norm), split across both cards, vLLM 0.35 with the fork's rebalancing at load, change
against `auto` (lost/gained):

| | GSM8K 1319 (auto 91.6%) | needles 32K (auto 90.4%) | tokens at 0.95, 32K |
|---|---|---|---|
| tq4, sliding native, stock protection | +1.2 | +0.9 | **0.94x** |
| tq4, sliding native, `boundary:0` (rebalanced) | +0.8 | +1.0 | **1.28x** |
| rebalanced against stock, paired | -0.4 (26/21, p=0.56) | +0.1 (53/54) | |

- **turboquant costs Laguna nothing in quality either way, and the rebalancing changes nothing
  there.** Its widest `k_norm` gain spread is 2.8 (layer 0), against Qwen3-4B's 22.6: no
  outlier channel, so protection had nothing to buy and the rebalancing little to move (2.8 to
  2.4). Across the two models **the gain spread says whether protection matters**: large, the
  rebalancing replaces it; small, it is harmless and the boundary layers' bytes come free.
- **Stock turboquant holds fewer tokens than 16-bit here, rebalanced 28% more**, where the
  facts predict 1.86x and 2.06x. Not wasted bytes: vLLM keeps one page size for every layer
  group, and the logs show it met by block size -- 16-bit sliding groups get 32-token blocks
  where the quantized ones keep 64 (`kv cache group sizes (64, 32, 32, 32)`), the same bytes a
  page. The cost is that 16-bit sliding layers take twice the blocks for what they hold, and
  they hold far more than their 512-token window: the window and the tokens in flight, ~4.7K
  a layer here, thirty layers of it. The facts price sliding layers at 16-bit under turboquant
  and still say twice what is measured, so the accounting is open -- for the fork to explain.
  Unchanged between 0.30 and 0.35 (fp8 with sliding native, Laguna-XS: 0.63x and 0.62x of fp8
  without, block sizes the same); the plugin's sliding-window turboquant work was on 0.28,
  whose page reconciliation raised block sizes instead (its turboquant-kv.md, part 1). Until
  then a fit's first prediction of turboquant on a sliding model is about twice what it holds
  -- one start corrects it (`choose.recalibrated`); `practical` is not corrected.

**Sliding layers native or quantized, with fp8.** vLLM's advice is to keep a hybrid's sliding
layers native even with fp8 (`--kv-cache-dtype-skip-layers sliding_window`): fp8's per-layer
overhead "may not amortize" over a small window. On Laguna-XS, same card pair and stack:

| | tokens at 0.95, 32K | decode 4K / 16K / 32K, against fp8 | 4 sequences at 16K |
|---|---|---|---|
| `auto` | 1.00x | 1.08 / 1.11 / 1.15 | 1.00x |
| fp8, sliding quantized | **1.74x** | 8.1 / 8.4 / 8.9 ms | **1.24x** |
| fp8, sliding native | 1.08x | 1.05 / 1.05 / 1.05 | 1.09x |
| tq4, sliding native, rebalanced | 1.28x | 1.09 / 1.12 / 1.14 | 1.00x |

- **Not here: quantizing the sliding layers wins on both axes** -- 61% more tokens, and decode a
  step 5% faster at every depth (14% with four sequences), where the overhead was to cost
  speed. 16-bit sliding layers cost twice the blocks for the window and tokens in flight they
  hold (above): the counterweight to the advice is larger than what it saves.
- render keeps sliding layers native only for turboquant, which cannot serve them -- never for
  fp8 -- and the measurements agree.
- **On Laguna fp8 holds more than turboquant and decodes faster**: turboquant is dominated on
  capacity and speed while it must keep the sliding layers 16-bit. fp8's quality on Laguna is
  unmeasured; the fit, measuring, chooses among them. Checked end to end: the
fork's rebalancing at load and the runner's after it give the same 1319 GSM8K items, every
one. The facts price it: turboquant 0.525 bytes an element with no layer native, its four
16-bit layers counted where they stay (`facts.protected_layers`); nvfp4 0.5625, its real
size, FlashInfer's workspace priced apart as it already was.

**ManifoldKV's own rebalancing was wrong on Qwen3.5-family models, and could drop K channels.**
Their QK norms are Gemma-style, the gain held as `1 + weight`, and
`attach_manifold_qk_norm_weights` read `weight` as the gain -- and gives a channel whose pair
reads as ~0 a factor of 0 (`torch.where(bar_gk > 1e-8, 1/d_q, 0)`), so near-zero raw weights
zeroed K channels outright, not merely rebalanced the wrong ones. Its NeoX-only pairing missed
interleaved RoPE besides. Reported to its author, who confirmed and fixed both
(pr/manifold-kv-upstream 133b3d7342, and the out-of-tree plugin, riceharvest/manifold-kv,
probing each norm's effective gain). Ornith's ManifoldKV figures here were measured with the
bug; its 32K needles saturate, so they could not show it.

## Open questions

- **Why 2-bit ManifoldKV loses 2.6-3.4 more on 32K needles under CUDA graphs**, when `auto`
  and 4b4b lose nothing. A lead, not a finding: its store path branches on graph capture --
  eager it may store whole contiguous sub-blocks together (`find_contiguous_full_subblocks`),
  captured it always takes the per-token fallback -- and its recent-token tail table is
  zeroed at capture and filled at replay. If generated tokens are quantized differently under
  graphs, it would show most at the fewest bits, and on tasks that attend to their own recent
  output, as listing sixteen values does. For the PR's author, with the eager-against-graphs
  pairs here.
- **Why the rebalancing costs FlashInfer's formats GSM8K** -- fp8 -2.8 and nvfp4 -3.3 against
  each as served (1319 items, p~1e-3 and 1e-8) -- when it helps turboquant and leaves `auto`
  exactly where it was. fp8 is a float format, whose relative error does not depend on scale,
  and emulated on real K (e4m3, scale 1.0) the rebalancing leaves fp8's error in q.k where it
  was (0.028 of the scores' spread before and after) and K's subnormal share unchanged. The
  two have FlashInfer in common, not a format: something in its path takes Q or K other than
  as the cache holds them. Avoided -- the fork rebalances for packed caches only -- so a
  curiosity, but one that may say what FlashInfer does to them as served.

## Data and reproducing

Every cell is in [data/kv-formats/](data/kv-formats/), one JSON a cell, named as its plan names
it -- `<stack>__<model>__<kv>__<instrument>[+variant]` -- with the request, the stack's
identity, what the engine resolved, the per-item results and a few sample outputs. `m030` is
vllm#72859's branch (0.30), `v035` the fork; `mkv035`-`mkv6` the fork with ManifoldKV's plugin at
c7664d6, 3196d3e, 71801e4, 764632b, a00f55d and d2d4f61, `giga1` GigaKV 012eae6, `g0` 23a5bef
and `giga2` 111e179.
`spec-sweep/` holds the speculation sweeps: a00f55d's unprefixed, `d2__` d2d4f61's, `g1__`
GigaKV 012eae6's, `g2__` 111e179's. `plugin-tool/` holds the three `auto` GSM8K runs on
0.30 made with the plugin's `gsm8k_kv.py`, which pair with the user's archive of that tool's runs
(the plugin's `tools/results/`) for the cross-stack drift figures.

    python -m vllm_untwisted.kvbench report docs/data/kv-formats \
        --ignore pkg.vllm-exl3-plugin --ignore pkg.vllm.dirty --ignore pkg.vllm.commit

The report pairs only cells of one stack identity; these runs span the plugin's working tree
changing under them, and the fork's Q/K rebalancing landing (it changes nothing but
turboquant with `boundary:0`), hence the `--ignore`s -- without them the same cells report
in separate groups. To run more:

    python -m vllm_untwisted.kvbench run manifold --stack m030=~/git/vllm-manifold-kv/.venv/bin/python \
        --out DIR --gpus 0,1
    python -m vllm_untwisted.kvbench run qkrep --stack v035=~/.venv/bin/python --out DIR --gpus 0,1
    python -m vllm_untwisted.kvbench run laguna --stack v035=~/.venv/bin/python --out DIR --gpus 0+1
