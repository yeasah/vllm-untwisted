// What a base model's eval set says of its quants, as the model cards plot it: size as
// served across, one metric up -- KLD on a log scale, since it spans orders of magnitude.
// The family a rule chooses within is in colour, one per quant line, filled where the rule
// allows a quant and hollow where its limits leave it out; everything else -- other families,
// references the catalogue does not carry (GGUF) -- is grey, for comparison. KLD falls
// smoothly with size along a line, so its points are joined into a trace per line; recall
// figures are too noisy for that and stay points. A limit is a dashed line. Clicking a point
// makes it a limit: one of the family, "around this value or better"; any other, "no worse
// than" it. Dragging a box zooms into it.
import { useRef, useState } from "react";
import type { EvalMember, Limit } from "../api/client";

export type Metric = "kld" | "retention" | "confident_errors";

export const METRIC_LABELS: Record<string, string> = {
  kld: "KLD", retention: "fact retention", confident_errors: "confident errors", bits: "bits",
};
export const LOWER_IS_BETTER: Record<Metric, boolean> = {
  kld: true, retention: false, confident_errors: true,
};

/** One colour per quant line, in the order the lines are listed. */
export const LINE_COLOURS = ["#4f46e5", "#0891b2", "#c026d3", "#ea580c", "#16a34a", "#be123c"];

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

interface Domain { x0: number; x1: number; y0: number; y1: number }

export function QualityChart({ members, metric, use, family, allowed, limits, onPick }: {
  members: EvalMember[];
  metric: Metric;
  use: "agentic" | "chat";
  family: string;
  /** Labels of the members the rule allows now; null while it is being resolved, when
   * nothing is drawn as left out. */
  allowed: Set<string> | null;
  limits: Limit[];
  onPick?: (m: EvalMember) => void;
}) {
  const [zoom, setZoom] = useState<Domain | null>(null);
  const [drag, setDrag] = useState<{ x: number; y: number; x2: number; y2: number } | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const shown = members.filter((m) => m.vram_gib != null && valueOf(m, metric, use) != null);
  if (!shown.length) return <p className="quiet">No member of the eval set is scored for {METRIC_LABELS[metric]}.</p>;

  const log = metric === "kld";
  const f = (v: number) => (log ? Math.log10(Math.max(v, 1e-6)) : v);
  const ys = shown.map((m) => valueOf(m, metric, use)!).filter((v) => !log || v > 0);
  const xs = shown.map((m) => m.vram_gib!);
  const full: Domain = (() => {
    const [x0, x1] = pad(Math.min(...xs), Math.max(...xs), 0.05);
    const [y0, y1] = pad(f(Math.min(...ys)), f(Math.max(...ys)), 0.08);
    return { x0, x1, y0, y1 };
  })();
  const d = zoom ?? full;
  const sx = (v: number) => L + ((v - d.x0) / (d.x1 - d.x0)) * (W - L - R);
  const sy = (v: number) => T + (1 - (f(v) - d.y0) / (d.y1 - d.y0)) * (H - T - B);

  // The family's lines, each its colour; a trace through each by size, for KLD.
  const mine = (m: EvalMember) => m.family === family && m.quant !== null;
  const lines = [...new Map(shown.filter(mine).map((m) => [m.quant!.id, m.quant!.name])).entries()];
  const colour = (m: EvalMember) =>
    LINE_COLOURS[lines.findIndex(([id]) => id === m.quant!.id) % LINE_COLOURS.length];
  const traces = log ? lines.map(([id]) => shown.filter((m) => mine(m) && m.quant!.id === id)
    .sort((a, b) => a.vram_gib! - b.vram_gib!)) : [];

  const limitLines = limits.filter((l) => l.metric === metric).map((l) => {
    const ref = l.no_worse_than ? members.find((m) => m.label === l.no_worse_than) : undefined;
    const v = l.no_worse_than ? (ref ? valueOf(ref, metric, use) : null) : (l.at_most ?? l.at_least ?? null);
    const what = l.no_worse_than ? `no worse than ${shortLabel(l.no_worse_than)}`
      : `${l.at_most != null ? "at most" : "at least"} ${formatMetric(metric, v)}`;
    return v == null ? null : { v, what };
  }).filter((x): x is { v: number; what: string } => x !== null);

  /** Where a pointer is, in the chart's own units -- null where the browser cannot say. */
  const at = (e: React.PointerEvent) => {
    const ctm = svgRef.current?.getScreenCTM?.();
    if (!ctm) return null;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm.inverse());
    return { x: p.x, y: p.y };
  };
  const finish = () => {
    if (drag && Math.abs(drag.x2 - drag.x) > 8 && Math.abs(drag.y2 - drag.y) > 8) {
      // Within the plot, wherever the pointer was let go.
      const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);
      const ux = (px: number) => d.x0 + ((clamp(px, L, W - R) - L) / (W - L - R)) * (d.x1 - d.x0);
      const uy = (py: number) => d.y0 + (1 - (clamp(py, T, H - B) - T) / (H - T - B)) * (d.y1 - d.y0);
      setZoom({ x0: ux(Math.min(drag.x, drag.x2)), x1: ux(Math.max(drag.x, drag.x2)),
                y0: uy(Math.max(drag.y, drag.y2)), y1: uy(Math.min(drag.y, drag.y2)) });
    }
    setDrag(null);
  };
  const unf = (t: number) => (log ? 10 ** t : t);

  return (
    <div className="qchartwrap">
      <div className="row legend">
        {lines.map(([id, name], i) => (
          <span key={id} className="key"><i style={{ background: LINE_COLOURS[i % LINE_COLOURS.length] }} />{name}</span>
        ))}
        {shown.some((m) => !mine(m)) && <span className="key"><i className="other" />other families and references</span>}
        <span className="quiet">filled: allowed · hollow: outside the limits · drag to zoom</span>
      </div>
      <div className="qchartplot">
      {/* In the plot's own corner, in the accent: zoomed is a state to see, and to leave. */}
      {zoom && (
        <button className="unzoom" style={{ top: `${(100 * (T + 6)) / H}%`, right: `${(100 * (R + 6)) / W}%` }}
                onClick={() => setZoom(null)}>reset zoom</button>
      )}
      <svg ref={svgRef} className="qchart" viewBox={`0 0 ${W} ${H}`} role="img"
           aria-label={`${METRIC_LABELS[metric]} against size`}>
        <defs><clipPath id="plot"><rect x={L} y={T} width={W - L - R} height={H - T - B} /></clipPath></defs>
        <rect x={L} y={T} width={W - L - R} height={H - T - B} className="plot"
              onPointerDown={(e) => {
                const p = at(e);
                if (!p) return;
                // Held until release, wherever the pointer goes -- over the box being drawn,
                // a point, or off the chart: only letting go ends a drag.
                e.currentTarget.setPointerCapture?.(e.pointerId);
                setDrag({ ...p, x2: p.x, y2: p.y });
              }}
              onPointerMove={(e) => { const p = at(e); if (drag && p) setDrag({ ...drag, x2: p.x, y2: p.y }); }}
              onPointerUp={finish} onPointerCancel={() => setDrag(null)} />
        {yTicks(d.y0, d.y1, log).map((t) => (
          <g key={t}>
            <line x1={L} x2={W - R} y1={sy(unf(t))} y2={sy(unf(t))} className="gridline" />
            <text x={L - 6} y={sy(unf(t)) + 4} textAnchor="end">{formatMetric(metric, unf(t))}</text>
          </g>
        ))}
        {xTicks(d.x0, d.x1).map((t) => (
          <text key={t} x={sx(t)} y={H - B + 16} textAnchor="middle">{t}</text>
        ))}
        <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle">GiB as served (language model, without embedding)</text>
        <text x={12} y={(T + H - B) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(T + H - B) / 2})`}>
          {METRIC_LABELS[metric]} · better {LOWER_IS_BETTER[metric] ? "↓" : "↑"}
        </text>
        <g clipPath="url(#plot)">
          {traces.map((line) => line.length > 1 && (
            <polyline key={line[0].quant!.id} className="trace" stroke={colour(line[0])}
                      points={line.map((m) => `${sx(m.vram_gib!)},${sy(valueOf(m, metric, use)!)}`).join(" ")} />
          ))}
          {limitLines.map(({ v, what }) => (
            <g key={what} className="limit">
              <line x1={L} x2={W - R} y1={sy(v)} y2={sy(v)} />
              <text x={W - R - 4} y={sy(v) - 4} textAnchor="end">{what}</text>
            </g>
          ))}
          {shown.map((m) => {
            const v = valueOf(m, metric, use)!;
            const ours = mine(m);
            const inside = !allowed || allowed.has(m.label);
            const cls = [ours ? (inside ? "allowed" : "left") : "other",
                         m.stale ? "stale" : "", onPick ? "pickable" : ""].join(" ");
            const tip = `${shortLabel(m.label)}${m.quant ? ` (${m.quant.name})` : " (reference)"}\n`
              + `${m.vram_gib!.toFixed(2)} GiB · ${METRIC_LABELS[metric]} ${formatMetric(metric, v)}`
              + (m.stale ? "\nevaluated on weights since replaced" : "")
              + (onPick ? `\nclick: ${ours ? "this value or better" : "no worse than this"}` : "");
            const p = { x: sx(m.vram_gib!), y: sy(v) };
            const c = ours ? colour(m) : undefined;
            return ours ? (
              <circle key={m.label} cx={p.x} cy={p.y} r={log ? 3.5 : 5} className={cls}
                      style={{ stroke: c, fill: inside ? c : undefined }}
                      onClick={onPick ? () => onPick(m) : undefined}><title>{tip}</title></circle>
            ) : (
              <rect key={m.label} x={p.x - 4} y={p.y - 4} width={8} height={8} className={cls}
                    onClick={onPick ? () => onPick(m) : undefined}><title>{tip}</title></rect>
            );
          })}
        </g>
        {drag && (
          <rect className="zoombox" x={Math.min(drag.x, drag.x2)} y={Math.min(drag.y, drag.y2)}
                width={Math.abs(drag.x2 - drag.x)} height={Math.abs(drag.y2 - drag.y)} />
        )}
      </svg>
      </div>
    </div>
  );
}

function pad(lo: number, hi: number, by: number): [number, number] {
  const span = hi - lo || Math.abs(hi) || 1;
  return [lo - span * by, hi + span * by];
}

function xTicks(lo: number, hi: number): number[] {
  const step = [0.5, 1, 2, 5, 10, 20, 50].find((s) => (hi - lo) / s <= 8) ?? 100;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) out.push(+t.toFixed(2));
  return out;
}

/** Ticks in the axis's own units (log10 on a log axis): decades and their 2s and 5s on a
 * log axis -- more of the steps between once zoomed in -- five steps otherwise. */
function yTicks(lo: number, hi: number, log: boolean): number[] {
  if (log) {
    const mults = hi - lo < 1 ? [1, 1.5, 2, 3, 4, 5, 6, 8] : [1, 2, 5];
    const out = [];
    for (let d = Math.floor(lo); d <= Math.ceil(hi); d++) {
      for (const m of mults) {
        const t = Math.log10(m * 10 ** d);
        if (t >= lo && t <= hi) out.push(t);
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
