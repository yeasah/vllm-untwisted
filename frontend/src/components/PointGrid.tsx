// Each KV dtype's contexts, as a fit or survey predicted or measured them -- each its share of
// base performance, where known: green within the
// bounds, struck through outside them (the reason on hover), bold where measured, ringed
// where chosen. With `onPick`, a cell is a choice a person can make directly.
import { useState } from "react";
import type { Point } from "../api/client";
import { k, KV_DTYPES, kvLabel } from "../names";

import { performanceOf } from "../names";

export function PointGrid({ points, choice, onPick }: {
  points: Point[];
  choice?: Point | null;
  onPick?: (p: Point) => void;
}) {
  // In one order, whatever is ruled out: rows that move when a bound changes are hard to follow.
  const rank = (d: string) => (KV_DTYPES as readonly string[]).indexOf(d);
  const dtypes = [...new Set(points.map((p) => p.kv_cache_dtype))].sort((a, b) => rank(a) - rank(b));
  const contexts = [...new Set(points.map((p) => p.context))].sort((a, b) => a - b);
  // One figure throughout: where any cell says its performance -- a KV type with a decode
  // cost of its own, on a model otherwise resident -- every cell does, 100% for none; its
  // tokens then in its title. Half the grid in each looked like two grids (the user,
  // 2026-12-30).
  const performance = points.some((p) => p.slowdown != null || p.speedup);
  return (
    <table className="grid">
      <thead>
        <tr><th />{contexts.map((c) => <th key={c}>{k(c)}</th>)}</tr>
      </thead>
      <tbody>
        {dtypes.map((d) => (
          <tr key={d}>
            <th title={d}>{kvLabel(d)}</th>
            {contexts.map((c) => {
              const p = points.find((x) => x.kv_cache_dtype === d && x.context === c);
              if (!p) return <td key={c} />;
              const tokens = p.kv_tokens ? `${Math.round(p.kv_tokens / 1024)}K tok` : null;
              const figure = performance ? performanceOf(p) : tokens;
              // What holds, its figure; what does not, "–" -- one way a row ends, whatever it
              // was measured in, its figure and why in its title (the user, 2026-12-30).
              const label = p.feasible ? figure ?? "ok" : "–";
              const tip = [p.why, !p.feasible && figure ? `would be ${figure}` : null,
                           p.feasible && performance && tokens ? `${tokens} of KV` : null]
                .filter(Boolean).join("; ");
              const chosen = choice && choice.kv_cache_dtype === d && choice.context === c;
              return (
                <td key={c} title={tip || (onPick ? "choose this" : undefined)}
                    onClick={onPick ? () => onPick(p) : undefined}
                    className={[p.feasible ? "ok" : "no", p.measured ? "measured" : "",
                                chosen ? "chosen" : "", onPick ? "pickable" : ""].join(" ").trim()}>
                  {label}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** The option a point is of, as a fit keys it: its quant, with its speculator (`Q@rev+spec`). */
function optionOf(p: Point): string { return p.quant ?? ""; }
/** Its concurrency, where points vary in it: at once, and the KV they share. */
function rungOf(p: Point): string {
  const q = p as Point & { sequences?: number | null; kv_reserve?: number | null };
  return q.sequences == null ? "" : `${q.sequences} at once${(q.kv_reserve ?? 1) > 1 ? `, ${q.kv_reserve}× the KV` : ""}`;
}

/** One slice of a fit's grid: one option -- quant, and speculator -- at one concurrency,
 * that slice's own contexts. A fit predicts every option at every rung of its ladder: drawn
 * at once, its cells were whichever point came first, across 127 contexts (Qwen3.8-27B on
 * single, 5,173 points; the user, 2026-12-30). The kept one's by default; another chosen. */
export function GridSlice({ points, keep }: {
  points: Point[];
  /** The option and concurrency to show first: what the fit kept, where it is among them. */
  keep?: { option: string; rung: string } | null;
}) {
  const options = [...new Set(points.map(optionOf))];
  const measured = points.find((p) => p.measured);
  const start = keep && options.includes(keep.option) ? keep
    : measured ? { option: optionOf(measured), rung: rungOf(measured) } : { option: options[0] ?? "", rung: "" };
  const [option, setOption] = useState(start.option);
  const ofOption = points.filter((p) => optionOf(p) === option);
  const rungs = [...new Set(ofOption.map(rungOf))];
  const [rung, setRung] = useState(start.rung);
  const shownRung = rungs.includes(rung) ? rung : rungs[0] ?? "";
  const shown = ofOption.filter((p) => rungOf(p) === shownRung && p.context > 0);
  return (
    <div className="gridslice">
      {(options.length > 1 || rungs.length > 1) && (
        <div className="row">
          {options.length > 1 && (
            <label className="field">of
              <select aria-label="grid option" value={option} onChange={(e) => setOption(e.target.value)}>
                {options.map((o) => <option key={o} value={o}>{o || "the quant measured"}</option>)}
              </select>
            </label>
          )}
          {rungs.length > 1 && (
            <label className="field">at
              <select aria-label="grid concurrency" value={shownRung} onChange={(e) => setRung(e.target.value)}>
                {rungs.map((r) => <option key={r} value={r}>{r}</option>)}
              </select>
            </label>
          )}
        </div>
      )}
      <PointGrid points={shown} />
    </div>
  );
}

/** What a fit kept, as a slice of its grid names it (`GridSlice`). */
export function keptSlice(kept: { quant?: { quant?: string | null; revision?: string | null } | null;
                                  speculator?: { method?: string; model?: string; name?: string } | null;
                                  sequences?: number | null; kv_reserve?: number | null } | null | undefined) {
  if (!kept) return null;
  const q = kept.quant?.revision ? `${kept.quant.quant}@${kept.quant.revision}` : "";
  const spec = kept.speculator
    ? kept.speculator.name ?? `${kept.speculator.method ?? "draft"} ${kept.speculator.model ?? "(its own head)"}` : null;
  const reserve = kept.kv_reserve ?? 1;
  return { option: q && spec ? `${q}+${spec}` : q,
           rung: kept.sequences == null ? "" : `${kept.sequences} at once${reserve > 1 ? `, ${reserve}× the KV` : ""}` };
}
