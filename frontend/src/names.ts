import { itemSaid, type PriorityItem } from "./components/PriorityList";
// KV cache dtypes as a person choosing would read them; vLLM's names stay in tooltips.
// `auto` is vLLM's word for "the model's own dtype" -- 16-bit, for everything served here.
// Most precise first, as the server orders them: ManifoldKV's 4-bit cache measures 16-bit's
// equal at 3.6x the tokens; turboquant the accurate older 4-bit cache, nvfp4 the fast one
// (docs/kv-formats.md).
export const KV_DTYPES = ["auto", "manifold_5b5b_fp16", "fp8", "int8_per_token_head", "manifold_4b4b",
  "turboquant_4bit_nc", "nvfp4", "manifold_2b2b"] as const;

const LABELS: Record<string, string> = {
  auto: "16-bit (model's own)",
  fp8: "8-bit fp8",
  manifold_5b5b_fp16: "5-bit ManifoldKV",
  int8_per_token_head: "8-bit int8",
  manifold_4b4b: "4-bit ManifoldKV",
  manifold_2b2b: "2-bit ManifoldKV",
  nvfp4: "4-bit nvfp4",
  turboquant_4bit_nc: "4-bit turboquant",
};

export const kvLabel = (dtype: string) => LABELS[dtype] ?? dtype;

export const k = (n: number) =>
  n >= 1024 * 1024 ? `${+(n / 1024 / 1024).toFixed(1)}M` : `${Math.round(n / 1024)}K`;

/** A slowdown as the priorities say performance: a share of base -- the model's fully
 * resident decode -- "72%" for 28% slower. */
export const ofBase = (slowdown: number) => `${Math.round((1 - slowdown) * 100)}%`;

/** A point's performance as a share of base: its placement's, times its speculator's
 * speedup where it has one -- "117%" for 22% slower at 1.5x. */
export const performanceOf = (p: { slowdown?: number | null; speedup?: number | null }) =>
  `${Math.round((1 - (p.slowdown ?? 0)) * (p.speedup ?? 1) * 100)}%`;

/** An intent's priorities, in order, as the list says them. */
export const listSaid = (items: PriorityItem[] | undefined) =>
  (items ?? []).map(itemSaid).join(" › ") || "none";
