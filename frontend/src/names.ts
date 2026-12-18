// KV cache dtypes as a person choosing would read them; vLLM's names stay in tooltips.
// `auto` is vLLM's word for "the model's own dtype" -- 16-bit, for everything served here.
// Most precise first, as the server orders them: turboquant the accurate 4-bit cache, nvfp4
// the fast one (the plugin's docs/kv-formats.md).
export const KV_DTYPES = ["auto", "fp8", "turboquant_4bit_nc", "nvfp4"] as const;

const LABELS: Record<string, string> = {
  auto: "16-bit (model's own)",
  fp8: "8-bit fp8",
  nvfp4: "4-bit nvfp4",
  turboquant_4bit_nc: "4-bit turboquant",
};

export const kvLabel = (dtype: string) => LABELS[dtype] ?? dtype;

export const k = (n: number) =>
  n >= 1024 * 1024 ? `${+(n / 1024 / 1024).toFixed(1)}M` : `${Math.round(n / 1024)}K`;

/** The priorities, as the guide names them. */
export const PRIORITY_LABELS: Record<string, string> = {
  quality: "quality", performance: "speed", kv_precision: "KV precision", context: "more context",
};

export const priorities = (prefer: string[]) =>
  prefer.map((p) => PRIORITY_LABELS[p] ?? p).join(" › ") || "none";

/** What a fit must hold, done the arithmetic of: the context, and with a reserve over one,
 * the KV that makes -- "at least 256K context ×1.5, 384K of KV". */
export const needed = (context: number, reserve: number) =>
  `at least ${k(context)} context` + (reserve > 1 ? ` ×${+reserve.toFixed(2)}, ${k(Math.ceil(context * reserve))} of KV` : "");
