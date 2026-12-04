// What is running: fetched once, then kept current from `engine.state` events, which carry
// everything about an engine's state (`api/app.py`, `engine_event`).
import { useEffect, useState } from "react";
import { api, type Engine } from "../api/client";
import { useEvents } from "../api/events";

export function Engines() {
  const [engines, setEngines] = useState<Map<string, Engine>>(new Map());
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.engines()
      .then((list) => setEngines(new Map(list.map((e) => [e.id, e]))))
      .catch((e) => setError(String(e.message ?? e)));
  }, []);

  useEvents("engine.state", ({ data }) => {
    const id = data.id as string;
    setEngines((prev) => {
      const next = new Map(prev);
      if (data.state === "stopped" || data.state === "failed") next.delete(id);
      else next.set(id, { ...(prev.get(id) ?? {}), ...data } as Engine);
      return next;
    });
  });

  // Under WSL: Windows paging an engine's VRAM to host RAM -- slow, not failing.
  useEvents("engine.paging", ({ data }) => {
    const id = data.id as string;
    setEngines((prev) => (prev.has(id)
      ? new Map(prev).set(id, { ...prev.get(id)!, paging: (data.paging as string | null) ?? null })
      : prev));
  });

  const stop = (id: string) => {
    // Said at once, before the manager's own `stopping` event arrives.
    setEngines((prev) => new Map(prev).set(id, { ...prev.get(id)!, state: "stopping" }));
    api.stopEngine(id).catch((x) => setError(x.message));
  };

  if (error) return <p className="error">{error}</p>;
  if (!engines.size) return <p className="quiet">Nothing is running.</p>;
  return (
    <table>
      <thead>
        <tr><th>engine</th><th>runs</th><th>slot</th><th>state</th><th>port</th>
          <th>started in</th><th>in flight</th><th /></tr>
      </thead>
      <tbody>
        {[...engines.values()].map((e) => (
          <tr key={e.id}>
            <td className="mono">{e.id}</td>
            <td>{e.intent ?? e.config}{e.trial ? <span className="tag">fit trial</span> : null}</td>
            <td>{e.slot}</td>
            <td><span className={`state ${e.state}`}>{e.state}</span>
              {e.paging && <span className="paging" title={e.paging}> ⚠ paged to host RAM</span>}</td>
            <td className="mono">{e.port ?? "–"}</td>
            <td>{e.startup_seconds ? `${e.startup_seconds.toFixed(0)}s` : "–"}</td>
            <td>{e.in_flight ?? 0}</td>
            <td><button disabled={e.state === "stopping"} onClick={() => stop(e.id)}>
              {e.state === "stopping" ? "stopping…" : "stop"}</button></td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
