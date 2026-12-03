// Each KV dtype's contexts, as a fit or survey predicted or measured them: green within the
// bounds, struck through outside them (the reason on hover), bold where measured, ringed
// where chosen.
import type { Point } from "../api/client";

const pct = (x: number) => `${Math.round(x * 100)}%`;

export function PointGrid({ points, choice }: { points: Point[]; choice?: Point | null }) {
  const dtypes = [...new Set(points.map((p) => p.kv_cache_dtype))];
  const contexts = [...new Set(points.map((p) => p.context))].sort((a, b) => a - b);
  return (
    <table className="grid">
      <thead>
        <tr><th />{contexts.map((c) => <th key={c}>{Math.round(c / 1024)}K</th>)}</tr>
      </thead>
      <tbody>
        {dtypes.map((d) => (
          <tr key={d}>
            <th>{d}</th>
            {contexts.map((c) => {
              const p = points.find((x) => x.kv_cache_dtype === d && x.context === c);
              if (!p) return <td key={c} />;
              const label = p.slowdown != null ? pct(p.slowdown)
                : p.kv_tokens ? `${Math.round(p.kv_tokens / 1024)}K tok` : p.feasible ? "ok" : "–";
              const chosen = choice && choice.kv_cache_dtype === d && choice.context === c;
              return (
                <td key={c} title={p.why ?? undefined}
                    className={[p.feasible ? "ok" : "no", p.measured ? "measured" : "",
                                chosen ? "chosen" : ""].join(" ").trim()}>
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
