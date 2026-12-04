// What clients can ask for, what each needs, and what fitting found -- fits fetched when an
// intent is opened, and again whenever a fit of it finishes.
import { useCallback, useEffect, useState } from "react";
import { api, type Fit, type Intent } from "../api/client";
import { useEvents } from "../api/events";
import { PointGrid } from "../components/PointGrid";
import { kvLabel } from "../names";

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
  // Made, changed or removed anywhere -- the guide, the CLI -- the list follows.
  useEvents("intent.changed", load);

  if (error) return <p className="error">{error}</p>;
  if (!intents) return <p className="quiet">Loading…</p>;
  if (!intents.length) return <p className="quiet">No intents yet.</p>;
  return (
    <div className="cards">
      {intents.map((i) => {
        const req = i.requirements as Requirements | null;
        return (
          <section key={i.id} className="card">
            <div className="cardhead">
              <h2 onClick={() => setOpen(open === i.id ? null : i.id)}>
                <span className="mono">{i.handle}</span>
                {i.name !== i.handle && <span className="quiet"> {i.name}</span>}
              </h2>
              <Delete intent={i} onDeleted={load} />
            </div>
            {req && (
              <p>
                {req.quant}@{req.revision} · at least {req.at_least.context.toLocaleString()} context
                ×{req.at_least.sequences} (KV {req.at_least.kv_reserve}×) · at most{" "}
                {pct(req.at_most.slowdown)} slower · prefer {req.prefer.join(" › ") || "nothing"}
                {Object.values(req.exclude).flat().length > 0 &&
                  ` · never ${Object.values(req.exclude).flat().map(kvLabel).join(", ")}`}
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

/** Delete, asked twice: once to offer, once to confirm -- an intent's fits go with it. */
function Delete({ intent, onDeleted }: { intent: Intent; onDeleted: () => void }) {
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  if (!asking) return <button className="add" onClick={() => setAsking(true)}>delete</button>;
  return (
    <span className="confirm">
      {error ? <span className="error">{error} </span>
             : <span>delete {intent.handle} and its fits? </span>}
      {!error && (
        <button onClick={() => api.deleteIntent(intent.id).then(onDeleted)
                                 .catch((e) => setError(e.message))}>delete</button>
      )}
      <button onClick={() => { setAsking(false); setError(null); }}>{error ? "ok" : "cancel"}</button>
    </span>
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
