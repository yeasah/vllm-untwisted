// KV cache dtypes as a person choosing would read them; vLLM's names stay in tooltips.
// `auto` is vLLM's word for "the model's own dtype" -- 16-bit, for everything served here.
export const KV_DTYPES = ["auto", "fp8", "nvfp4", "turboquant_4bit_nc"] as const;

const LABELS: Record<string, string> = {
  auto: "16-bit (model's own)",
  fp8: "8-bit fp8",
  nvfp4: "4-bit nvfp4",
  turboquant_4bit_nc: "4-bit turboquant",
};

export const kvLabel = (dtype: string) => LABELS[dtype] ?? dtype;

export const k = (n: number) =>
  n >= 1024 * 1024 ? `${+(n / 1024 / 1024).toFixed(1)}M` : `${Math.round(n / 1024)}K`;
