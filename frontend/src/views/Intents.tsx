// What clients can ask for, what each needs, and what fitting found -- fits fetched when an
// intent is opened, and again whenever a fit of it finishes.
import { useCallback, useEffect, useState } from "react";
import { api, type Fit, type Intent } from "../api/client";
import { useEvents } from "../api/events";

interface Requirements {
  quant: string;
  revision: string;
  at_least: { context: number; sequences: number; kv_reserve: number };
  at_most: { slowdown: number };
  exclude: Record<string, string[]>;
  prefer: string[];
}

const pct = (x: number) => `${Math.round(x * 100)}%`;

export function Intents() {
  const [intents, setIntents] = useState<Intent[] | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    api.intents().then(setIntents).catch((e) => setError(e.message));
  }, []);
  useEffect(load, [load]);
  useEvents("fit.done", load);

  if (error) return <p className="error">{error}</p>;
  if (!intents) return <p className="quiet">Loading…</p>;
  if (!intents.length) return <p className="quiet">No intents yet.</p>;
  return (
    <div className="cards">
      {intents.map((i) => {
        const req = i.requirements as Requirements | null;
        return (
          <section key={i.id} className="card">
            <h2 onClick={() => setOpen(open === i.id ? null : i.id)}>
              <span className="mono">{i.handle}</span> <span className="quiet">{i.name}</span>
            </h2>
            {req && (
              <p>
                {req.quant}@{req.revision} · at least {req.at_least.context.toLocaleString()} context
                ×{req.at_least.sequences} (KV {req.at_least.kv_reserve}×) · at most{" "}
                {pct(req.at_most.slowdown)} slower · prefer {req.prefer.join(" › ") || "nothing"}
                {Object.values(req.exclude).flat().length > 0 &&
                  ` · never ${Object.values(req.exclude).flat().join(", ")}`}
              </p>
            )}
            <p className="quiet">
              {i.runs?.length
                ? i.runs.map((r) => `${r.configuration}${r.slot ? ` in ${r.slot}` : " (by hand)"}`).join(", ")
                : req ? "not fitted" : "nothing to run"}
            </p>
            {open === i.id && <Fits intent={i.id} />}
          </section>
        );
      })}
    </div>
  );
}

function Fits({ intent }: { intent: string }) {
  const [fits, setFits] = useState<Fit[] | null>(null);
  const load = useCallback(() => {
    api.fits(intent).then(setFits).catch(() => setFits([]));
  }, [intent]);
  useEffect(load, [load]);
  useEvents("fit.done", ({ data }) => data.intent === intent && load());

  if (!fits) return <p className="quiet">Loading fits…</p>;
  if (!fits.length) return <p className="quiet">Never fitted.</p>;
  return (
    <>
      {fits.map((f) => (
        <div key={f.slot_id ?? f.slot} className="fit">
          <h3>{f.slot}: {f.config ?? "nothing fits"}</h3>
          {f.stale.map((s) => <p key={s} className="warn">stale: {s}</p>)}
          {f.improvable.map((s) => <p key={s} className="note">a refit might do better: {s}</p>)}
          {f.compromises.map((c) => <p key={c.detail} className="note">would fit with {c.detail}</p>)}
          {f.points.length > 0 && <PointGrid points={f.points} />}
        </div>
      ))}
    </>
  );
}

/** Each KV dtype's contexts, as the fit predicted or measured them. */
function PointGrid({ points }: { points: Fit["points"] }) {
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
                : p.kv_tokens ? `${Math.round(p.kv_tokens / 1024)}K tok` : "ok";
              return (
                <td key={c} title={p.why ?? undefined}
                    className={`${p.feasible ? "ok" : "no"}${p.measured ? " measured" : ""}`}>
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
