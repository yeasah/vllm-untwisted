// What a base model's eval set says of its quants, as the model cards plot it: size as
// served across, one metric up -- KLD on a log scale, since it spans orders of magnitude.
// The family a rule chooses within is in colour, filled where the rule allows a quant and
// hollow where its limits leave it out; everything else -- other families, references the
// catalogue does not carry (GGUF) -- is grey, for comparison. A limit is a dashed line.
// Clicking a point makes it a limit: one of the family, "around this value or better"; any
// other, "no worse than" it.
import type { EvalMember, Limit } from "../api/client";

export type Metric = "kld" | "retention" | "confident_errors";

export const METRIC_LABELS: Record<string, string> = {
  kld: "KLD", retention: "fact retention", confident_errors: "confident errors", bits: "bits",
};
export const LOWER_IS_BETTER: Record<Metric, boolean> = {
  kld: true, retention: false, confident_errors: true,
};

export function valueOf(m: EvalMember, metric: Metric, use: "agentic" | "chat"): number | null {
  return metric === "kld" ? m.kld[use] : m[metric];
}

/** "yeasah 4.00bpw", "unsloth UD-Q4_K_M": who published it, and which. */
export function shortLabel(label: string): string {
  const m = /^(?:ref:)?([^/@]+)\/[^@]+(?:@(.+))?$/.exec(label);
  return m ? `${m[1]} ${m[2] ?? "main"}` : label;
}

export function formatMetric(metric: string, v: number | null | undefined): string {
  if (v == null) return "–";
  if (metric === "kld") return v.toPrecision(2);
  if (metric === "bits") return `${v.toFixed(2)} bpw`;
  return `${(v * 100).toFixed(1)}%`;
}

const W = 640, H = 300, L = 56, R = 16, T = 14, B = 40;

export function QualityChart({ members, metric, use, family, allowed, limits, onPick }: {
  members: EvalMember[];
  metric: Metric;
  use: "agentic" | "chat";
  family: string;
  /** Labels of the members the rule allows now. */
  allowed: Set<string>;
  limits: Limit[];
  onPick?: (m: EvalMember) => void;
}) {
  const shown = members.filter((m) => m.vram_gib != null && valueOf(m, metric, use) != null);
  if (!shown.length) return <p className="quiet">No member of the eval set is scored for {METRIC_LABELS[metric]}.</p>;
  const log = metric === "kld";
  const ys = shown.map((m) => valueOf(m, metric, use)!).filter((v) => !log || v > 0);
  const xs = shown.map((m) => m.vram_gib!);
  const [x0, x1] = pad(Math.min(...xs), Math.max(...xs), 0.05);
  const f = (v: number) => (log ? Math.log10(Math.max(v, 1e-6)) : v);
  const [y0, y1] = pad(f(Math.min(...ys)), f(Math.max(...ys)), 0.08);
  const sx = (v: number) => L + ((v - x0) / (x1 - x0)) * (W - L - R);
  const sy = (v: number) => T + (1 - (f(v) - y0) / (y1 - y0)) * (H - T - B);
  const lines = limits.filter((l) => l.metric === metric).map((l) => {
    const ref = l.no_worse_than ? members.find((m) => m.label === l.no_worse_than) : undefined;
    const v = l.no_worse_than ? (ref ? valueOf(ref, metric, use) : null) : (l.at_most ?? l.at_least ?? null);
    const what = l.no_worse_than ? `no worse than ${shortLabel(l.no_worse_than)}`
      : `${l.at_most != null ? "at most" : "at least"} ${formatMetric(metric, v)}`;
    return v == null ? null : { v, what };
  }).filter((x): x is { v: number; what: string } => x !== null);

  return (
    <svg className="qchart" viewBox={`0 0 ${W} ${H}`} role="img"
         aria-label={`${METRIC_LABELS[metric]} against size`}>
      {yTicks(y0, y1, log).map((t) => (
        <g key={t}>
          <line x1={L} x2={W - R} y1={sy(t)} y2={sy(t)} className="gridline" />
          <text x={L - 6} y={sy(t) + 4} textAnchor="end">{formatMetric(metric, t)}</text>
        </g>
      ))}
      {xTicks(x0, x1).map((t) => (
        <text key={t} x={sx(t)} y={H - B + 16} textAnchor="middle">{t}</text>
      ))}
      <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle">GiB as served (language model, without embedding)</text>
      <text x={12} y={(T + H - B) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(T + H - B) / 2})`}>
        {METRIC_LABELS[metric]} · better {LOWER_IS_BETTER[metric] ? "↓" : "↑"}
      </text>
      {lines.map(({ v, what }) => (
        <g key={what} className="limit">
          <line x1={L} x2={W - R} y1={sy(v)} y2={sy(v)} />
          <text x={W - R - 4} y={sy(v) - 4} textAnchor="end">{what}</text>
        </g>
      ))}
      {shown.map((m) => {
        const v = valueOf(m, metric, use)!;
        const mine = m.family === family && m.quant !== null;
        const cls = [mine ? (allowed.has(m.label) ? "allowed" : "left") : "other",
                     m.stale ? "stale" : "", onPick ? "pickable" : ""].join(" ");
        const tip = `${shortLabel(m.label)}${m.quant ? ` (${m.quant.name})` : " (reference)"}\n`
          + `${m.vram_gib!.toFixed(2)} GiB · ${METRIC_LABELS[metric]} ${formatMetric(metric, v)}`
          + (m.stale ? "\nevaluated on weights since replaced" : "")
          + (onPick ? `\nclick: ${mine ? "this value or better" : "no worse than this"}` : "");
        const at = { x: sx(m.vram_gib!), y: sy(v) };
        return mine ? (
          <circle key={m.label} cx={at.x} cy={at.y} r={5} className={cls}
                  onClick={onPick ? () => onPick(m) : undefined}><title>{tip}</title></circle>
        ) : (
          <rect key={m.label} x={at.x - 4} y={at.y - 4} width={8} height={8} className={cls}
                onClick={onPick ? () => onPick(m) : undefined}><title>{tip}</title></rect>
        );
      })}
    </svg>
  );
}

function pad(lo: number, hi: number, by: number): [number, number] {
  const span = hi - lo || Math.abs(hi) || 1;
  return [lo - span * by, hi + span * by];
}

function xTicks(lo: number, hi: number): number[] {
  const step = [1, 2, 5, 10, 20, 50].find((s) => (hi - lo) / s <= 8) ?? 100;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) out.push(t);
  return out;
}

/** Ticks in data units: decades and their 2s and 5s on a log axis, five steps otherwise. */
function yTicks(lo: number, hi: number, log: boolean): number[] {
  if (log) {
    const out = [];
    for (let d = Math.floor(lo); d <= Math.ceil(hi); d++) {
      for (const m of [1, 2, 5]) {
        const v = m * 10 ** d;
        if (Math.log10(v) >= lo && Math.log10(v) <= hi) out.push(v);
      }
    }
    return out;
  }
  const raw = (hi - lo) / 5;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw)!;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) out.push(+t.toFixed(10));
  return out;
}
