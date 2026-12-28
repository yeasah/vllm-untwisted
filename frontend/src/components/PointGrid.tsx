// Each KV dtype's contexts, as a fit or survey predicted or measured them -- each its share of
// base performance, where known: green within the
// bounds, struck through outside them (the reason on hover), bold where measured, ringed
// where chosen. With `onPick`, a cell is a choice a person can make directly.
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
              const label = p.slowdown != null || p.speedup ? performanceOf(p)
                : p.kv_tokens ? `${Math.round(p.kv_tokens / 1024)}K tok` : p.feasible ? "ok" : "–";
              const chosen = choice && choice.kv_cache_dtype === d && choice.context === c;
              return (
                <td key={c} title={p.why ?? (onPick ? "choose this" : undefined)}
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
