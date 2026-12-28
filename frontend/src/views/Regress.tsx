// The regression suite (`GET /api/regress`): which intents it refits and on which slots,
// a run of it, and what each run found -- each slot's new fit against the one it replaced.
// Refitting by hand to see whether fitting still does right, after every change, gets old.
import { useCallback, useEffect, useState } from "react";
import { api, type Intent, type RegressRun, type RegressState } from "../api/client";
import { useEvents } from "../api/events";
import { Act } from "../components/Act";

const VERDICT_CLASS: Record<string, string> = { held: "fitted", changed: "degraded", regressed: "stale" };

export function Regress() {
  const [state, setState] = useState<RegressState | null>(null);
  const [intents, setIntents] = useState<Intent[]>([]);
  const [slots, setSlots] = useState<string[]>([]);
  const [shown, setShown] = useState<string | null>(null);
  const [run, setRun] = useState<RegressRun | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(() => {
    api.regress().then(setState).catch((e) => setError(e.message));
    api.intents().then(setIntents).catch(() => {});
    api.box().then((b) => setSlots(b.slots.map((s) => s.name))).catch(() => {});
  }, []);
  useEffect(load, [load]);
  useEvents("regress.started", load);
  useEvents("regress.done", load);
  const latest = state?.runs[0]?.id ?? null;
  const which = shown ?? latest;
  useEffect(() => {
    if (which) api.regressRun(which).then(setRun).catch((e) => setError(e.message));
    else setRun(null);
  }, [which, state]);

  if (!state) return error ? <p className="error">{error}</p> : <p className="quiet">Loading…</p>;
  const running = state.runs.find((r) => r.state === "running" || r.state === "cancelling");
  const inSuite = new Map(state.suite.map((i) => [i.intent, i.slots]));
  const save = (next: Map<string, string[] | null>) =>
    api.putSuite([...next.entries()].map(([intent, s]) => ({ intent, slots: s })))
      .then(setState).catch((e) => setError(e.message));
  const toggle = (id: string, on: boolean) => {
    const next = new Map(inSuite);
    if (on) next.set(id, null); else next.delete(id);
    save(next);
  };
  const toggleSlot = (id: string, slot: string, on: boolean) => {
    const was = inSuite.get(id) ?? slots;
    const now = on ? [...new Set([...was, slot])] : was.filter((s) => s !== slot);
    const next = new Map(inSuite);
    next.set(id, now.length === slots.length ? null : now);
    save(next);
  };
  const fittable = intents.filter((i) => i.requirements);

  return (
    <div className="regress">
      <section className="card">
        <div className="cardhead">
          <h2>Regression suite</h2>
          <a className="quietlink" href="#/models">← all models</a>
        </div>
        <p className="quiet">
          Refits of the models chosen here, each new fit judged against the one it replaced: anything
          downloaded for a refit with nothing changed, another choice or less context, more starts, a
          measurement far from its prediction. A run takes as long as its fits -- the GPUs are the
          suite's until it ends.
        </p>
        <table className="suite">
          <thead><tr><th>in the suite</th><th>model</th><th>slots</th></tr></thead>
          <tbody>
            {fittable.map((i) => {
              const on = inSuite.has(i.id);
              const mine = inSuite.get(i.id) ?? slots;
              return (
                <tr key={i.id} className={on ? "" : "off"}>
                  <td><input type="checkbox" checked={on} disabled={!!running}
                             onChange={(e) => toggle(i.id, e.target.checked)} /></td>
                  <td><span className="mono">{i.handle}</span></td>
                  <td>{slots.map((s) => (
                    <label key={s} className="check inline">
                      <input type="checkbox" checked={on && mine.includes(s)} disabled={!on || !!running}
                             onChange={(e) => toggleSlot(i.id, s, e.target.checked)} />{s}
                    </label>
                  ))}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <div className="row">
          {running ? (
            <>
              <span className="quiet"><span className="spinner" aria-hidden />refitting the suite…</span>
              <Act run={() => api.cancelRegress(running.id).then(load)}>cancel</Act>
            </>
          ) : (
            <Act className="primary" disabled={!state.suite.length}
                 run={() => api.startRegress().then(load).catch((e) => setError(e.message))}>
              Run the suite</Act>
          )}
        </div>
        {error && <p className="error">{error}</p>}
      </section>

      {state.runs.length > 0 && (
        <section className="card">
          <div className="cardhead">
            <h2>Runs</h2>
            <select value={which ?? ""} onChange={(e) => setShown(e.target.value)}>
              {state.runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {new Date(r.started_at * 1000).toLocaleString()} -- {r.state}
                  {r.state === "done" ? `: ${r.counts.regressed} regressed, ${r.counts.changed} changed, ${r.counts.held} held` : ""}
                </option>
              ))}
            </select>
          </div>
          {run && (
            <table className="report">
              <thead><tr><th /><th>model @ slot</th><th>before</th><th>after</th><th>findings</th></tr></thead>
              <tbody>
                {run.items.map((item) => (
                  <tr key={`${item.intent}:${item.slot}`}>
                    <td className={`verdict ${VERDICT_CLASS[item.verdict ?? ""] ?? "none"}`}>{item.verdict ?? "…"}</td>
                    <td><span className="mono">{item.handle}</span> @ {item.slot}</td>
                    <td className="quiet">{describe(item.before)}</td>
                    <td>{item.after ? describe(item.after) : ""}</td>
                    <td>
                      {(item.findings ?? []).map((f, n) => (
                        <div key={n} className={f.level === "bad" ? "error" : "note"}>{f.what}</div>
                      ))}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      )}
    </div>
  );
}

function describe(s: RegressRun["items"][number]["before"]): string {
  if (!s) return "no fit";
  if (!s.kept) return "nothing fits";
  const parts = [s.quant, s.kv_cache_dtype && `${s.kv_cache_dtype} KV`].filter(Boolean).join(" ");
  return `${parts || "its configuration"}${s.context ? ` at ${Math.round(s.context / 1024)}K` : ""}`
    + `${s.slowdown ? `, ~${Math.round((1 - s.slowdown) * 100)}% of base` : ""}`
    + ` · ${s.starts} start${s.starts === 1 ? "" : "s"}${s.seconds ? `, ${Math.round(s.seconds / 60)} min` : ""}`;
}
