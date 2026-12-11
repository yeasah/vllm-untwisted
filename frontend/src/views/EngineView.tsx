// One engine (`#/engine/<id>`), reached from the Engines page: what it is doing, what it
// serves, what it holds -- of its cards, split as its start reported it into weights, KV
// cache and the rest, and of host RAM into pinned experts, the token embedding and the rest
// -- where its experts are, if it caches them, and its log as it is written.
import { useEffect, useRef, useState } from "react";
import { api, type Engine } from "../api/client";
import { useEvents } from "../api/events";
import { colourOf, quietly, type Usage } from "./Engines";
import { RunsAs } from "../components/RunsAs";

const gib = (v: number) => `${v.toFixed(2)} GiB`;
const LINES = 2000;

function engineId(): string | null {
  const parts = window.location.hash.replace(/^#\/?/, "").split("/");
  return parts[0] === "engine" && parts[1] ? decodeURIComponent(parts[1]) : null;
}

export function EngineView() {
  const [id, setId] = useState<string | null>(engineId);
  useEffect(() => {
    const onHash = () => setId(engineId());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const [engine, setEngine] = useState<Engine | null>(null);
  const [ids, setIds] = useState<string[]>([]);
  const [usage, setUsage] = useState<Usage | null>(null);
  const [gone, setGone] = useState(false);
  const [log, setLog] = useState<string[]>([]);
  const [follow, setFollow] = useState(true);
  const box = useRef<HTMLPreElement>(null);

  useEffect(() => {
    if (!id) return;
    setGone(false);
    setLog([]);
    api.engines().then((all) => {
      setIds(all.map((e) => e.id));
      const e = all.find((x) => x.id === id) ?? null;
      setEngine(e);
      setGone(!e);
      if (e && "vram" in (e.resources ?? {})) setUsage(e.resources as unknown as Usage);
    }).catch(() => setGone(true));
    api.engineLog(id).then((l) => setLog(l.lines)).catch(() => {});
  }, [id]);
  useEvents("engine.state", ({ data }) => {
    if (data.id !== id) return;
    if (data.state === "stopped" || data.state === "failed") setGone(true);
    setEngine((e) => (e ? { ...e, ...data } as Engine : e));
  });
  useEvents("engine.log", ({ data }) => {
    if (data.id !== id) return;
    setLog((l) => [...l, String(data.line)].slice(-LINES));
  });
  useEvents("devices.sample", ({ data }) => {
    const all = data.engines as Record<string, Usage> | undefined;
    if (id && all?.[id]) setUsage(all[id]);
  });
  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [log, follow]);

  if (!id) return <p className="quiet">No engine: choose one on the Dashboard.</p>;
  if (!engine) return <p className="quiet">{gone ? "That engine is not running." : "Loading…"} <a className="quietlink" href="#/dashboard">← dashboard</a></p>;
  const f = engine.facts ?? {};
  const num = (k: string) => (f[k] != null && f[k] !== "" ? Number(String(f[k]).replace(/,/g, "")) : null);
  const launched = (engine.launched ?? {}) as Record<string, unknown>;
  const vram = Object.values(usage?.vram ?? {}).reduce((a, b) => a + b, 0);
  const weights = num("weights_gib");
  const kv = num("available_kv_cache_gib");
  const pinned = num("experts_pinned_gib");
  const embedding = num("embedding_host_gib");
  const status = engine.state !== "ready" ? engine.state
    : engine.in_flight ? `serving ${engine.in_flight} request${engine.in_flight > 1 ? "s" : ""}`
    : `idle for ${Math.round((engine.idle_seconds ?? 0) / 60)} min`;

  return (
    <div className="engineview">
      <section className="card">
        <div className="cardhead">
          <h2><i className="chip" style={{ background: colourOf(ids, engine.id) }} />
            <span className="mono">{engine.id}</span> <span className={`state ${engine.state}`}>{status}</span>
            {gone && <span className="quiet"> -- no longer running</span>}
            {engine.paging && <span className="paging" title={engine.paging}> ⚠ paged to host RAM</span>}</h2>
          {engine.state === "starting" && engine.downloading && (
            <p className="quiet">Downloading {engine.downloading} first: it starts offline, reading only the cache.</p>
          )}
          {engine.state === "starting" && quietly(usage ?? undefined) && <p className="warn">{quietly(usage ?? undefined)}</p>}
          <a className="quietlink" href="#/dashboard">← dashboard</a>
        </div>
        <p>
          {engine.intent ? <>Serves <b className="mono">{engine.intent}</b>
            {engine.intent_modes?.length ? <> with modes {engine.intent_modes.join(", ")}</> : null}</> : "Runs a configuration by hand"}
          {" "}· {engine.config} in {engine.slot ?? "the whole box"}
          {engine.trial && <span className="tag">fit trial</span>}
        </p>
        <p className="quiet">
          {String(launched.model ?? "")}{launched.revision ? `@${String(launched.revision)}` : ""}
          {launched.max_model_len ? ` · ${Number(launched.max_model_len).toLocaleString()} context` : ""}
          {launched.max_num_seqs ? ` · ${String(launched.max_num_seqs)} sequences` : ""}
          {` · ${String(launched.kv_cache_dtype ?? "auto")} KV`}
          {launched.gpu_memory_utilization ? ` · ${String(launched.gpu_memory_utilization)} of its card` : ""}
          {launched.max_lora_rank ? ` · LoRA rank ${String(launched.max_lora_rank)}` : ""}
          {engine.port ? ` · port ${engine.port}` : ""}
          {engine.startup_seconds ? ` · started in ${engine.startup_seconds.toFixed(0)} s` : ""}
        </p>
      </section>

      <section className="card">
        <h3>What it holds</h3>
        {usage ? (
          <table className="holds">
            <tbody>
              <tr><th>VRAM</th><td>{gib(vram)}</td>
                <td className="quiet">
                  {usage.vram_source === "budget" ? "its budget -- the driver does not say what each process holds here"
                    : usage.vram_source === "starting" ? "what its cards have lost since it was placed: it is still starting"
                    : "as the driver reports it"}
                  {weights != null ? ` · weights ${gib(weights)}` : ""}{kv != null ? ` · KV cache ${gib(kv)}` : ""}
                  {weights != null && kv != null && vram > weights + kv ? ` · the rest ${gib(vram - weights - kv)}` : ""}
                </td></tr>
              {Object.keys(usage.vram).length > 1 && Object.entries(usage.vram).map(([u, v]) => (
                <tr key={u}><th className="quiet">{u.slice(0, 12)}…</th><td>{gib(v)}</td><td /></tr>
              ))}
              <tr><th>Host RAM</th><td>{gib(usage.host_gib)}</td>
                <td className="quiet">
                  {pinned != null ? `experts pinned ${gib(pinned)}` : ""}
                  {embedding != null ? `${pinned != null ? " · " : ""}token embedding ${gib(embedding)}` : ""}
                  {(pinned != null || embedding != null) && ` · the rest ${gib(Math.max(usage.host_gib - (pinned ?? 0) - (embedding ?? 0), 0))}`}
                </td></tr>
            </tbody>
          </table>
        ) : <p className="quiet">Not sampled yet.</p>}
        {f.experts_vram_pct != null && (
          <p>
            Experts: <b>{String(f.experts_vram_pct)}%</b> in VRAM ({String(f.experts_vram_gib)} GiB),
            {" "}{String(f.experts_host_pct ?? 0)}% in host RAM ({String(f.experts_host_gib ?? 0)} GiB),
            {" "}{String(f.experts_disk_pct ?? 0)}% on disk ({String(f.experts_disk_gib ?? 0)} GiB)
            {f.experts_idle_gib && Number(f.experts_idle_gib) > 0 ? ` · ${String(f.experts_idle_gib)} GiB pinned and idle` : ""}
          </p>
        )}
        <p className="quiet">Live inference statistics will follow, from the engine's own metrics.</p>
      </section>

      {engine.config_yaml && (
        <section className="card">
          <details>
            <summary><h3 className="inline">What it runs</h3> <span className="quiet">-- its config.yaml and command, to run it by hand</span></summary>
            <RunsAs config={engine.config_yaml} command={engine.command ?? ""} />
          </details>
        </section>
      )}

      <section className="card">
        <div className="cardhead">
          <h3>Its log</h3>
          <label className="check"><input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> follow</label>
        </div>
        <pre className="enginelog" ref={box}>{log.join("\n")}</pre>
      </section>
    </div>
  );
}
