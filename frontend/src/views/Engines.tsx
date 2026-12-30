// What is running: fetched once, then kept current from `engine.state` events, which carry
// everything about an engine's state (`api/app.py`, `engine_event`), and `devices.sample`,
// which says every couple of seconds what each card is doing and what each engine holds.
// At the top, each card -- an engine's colour for what it holds, "other" for whatever else
// uses the card -- with its compute, power and temperature; and host RAM, the same way.
import { useCallback, useEffect, useState } from "react";
import { api, type Box, type Device, type Engine, type Startable, type Watched } from "../api/client";
import { useEvents } from "../api/events";
import { Act } from "../components/Act";

/** One colour an engine, the same in every bar and chip on the page. */
export const ENGINE_COLOURS = ["#4f46e5", "#0891b2", "#c026d3", "#ea580c", "#16a34a", "#be123c", "#ca8a04"];

export function colourOf(ids: string[], id: string): string {
  const i = [...ids].sort().indexOf(id);
  return ENGINE_COLOURS[(i < 0 ? 0 : i) % ENGINE_COLOURS.length];
}

export interface Usage {
  vram: Record<string, number>; vram_source: string; host_gib: number;
  /** A start that has written nothing for this long, in seconds; null once it is up. */
  quiet_seconds?: number | null;
}

/** Past this long without a line, a start is said to be waiting on something. */
export const QUIET_SAYS = 30;

/** "no output for 1m 15s": a start that has gone quiet, and the likeliest why. */
export function quietly(usage: Usage | undefined): string | null {
  const s = usage?.quiet_seconds;
  if (s == null || s < QUIET_SAYS) return null;
  const m = Math.floor(s / 60);
  // Engines start offline, their weights downloaded first: quiet is the disk, or a
  // compile, not the hub (as the user found it, in a container on a slow volume).
  return `no output for ${m ? `${m}m ` : ""}${s % 60}s -- it may be reading weights from a slow disk, or compiling; `
    + "its log says what it did last";
}
type Host = { total_gib: number; available_gib: number; limit_gib: number | null } | null;

const gib = (v: number) => `${v.toFixed(1)} GiB`;

export function Engines() {
  const [engines, setEngines] = useState<Map<string, Engine>>(new Map());
  const [devices, setDevices] = useState<Device[]>([]);
  const [cards, setCards] = useState<Record<string, Watched>>({});
  const [usage, setUsage] = useState<Record<string, Usage>>({});
  const [host, setHost] = useState<Host>(null);
  // What has been measured of the box: each card's link, the model cache's disk.
  const [box, setBox] = useState<Box | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.engines()
      .then((list) => {
        setEngines(new Map(list.filter((e) => !(e.trial && e.state === "failed")).map((e) => [e.id, e])));
        setUsage(Object.fromEntries(list.filter((e) => e.resources && "vram" in e.resources)
          .map((e) => [e.id, e.resources as unknown as Usage])));
      })
      .catch((e) => setError(String(e.message ?? e)));
    api.devices().then((d) => setDevices(d.devices.filter((x) => x.present))).catch(() => {});
    api.box().then((b) => { setHost(b.memory); setBox(b); }).catch(() => {});
  }, []);
  useEvents("box.measured", () => { api.box().then(setBox).catch(() => {}); });

  useEvents("engine.state", ({ data }) => {
    const id = data.id as string;
    setEngines((prev) => {
      const next = new Map(prev);
      // Failed, it stays -- apart from what runs -- until dismissed: its reason and its log
      // are what someone needs to see (an engine dead while serving, 2026-12-14). Not a fit's
      // trial: a start that would not hold is what a fit is for finding, and its page says
      // so, log and all -- here, a fit of any size buried what failed in earnest.
      if (data.state === "stopped" || (data.state === "failed" && data.trial)) next.delete(id);
      // Dismissed, it is "stopping" to the manager: still a failure here until it is gone.
      else if (data.state === "stopping" && prev.get(id)?.state === "failed") return prev;
      else next.set(id, { ...(prev.get(id) ?? {}), ...data } as Engine);
      return next;
    });
  });
  useEvents("devices.sample", ({ data }) => {
    // An engine the manager no longer has -- its end missed -- is not shown as if it ran.
    const live = data.live as string[] | undefined;
    if (live) setEngines((prev) => {
      const gone = [...prev.keys()].filter((id) => !live.includes(id) && prev.get(id)!.state !== "failed");
      if (!gone.length) return prev;
      const next = new Map(prev);
      gone.forEach((id) => next.delete(id));
      return next;
    });
    setCards(data.cards as Record<string, Watched>);
    setUsage((data.engines as Record<string, Usage>) ?? {});
    if (data.host) setHost(data.host as Host);
  });
  // Under WSL: Windows paging an engine's VRAM to host RAM -- slow, not failing.
  useEvents("engine.paging", ({ data }) => {
    const id = data.id as string;
    setEngines((prev) => (prev.has(id)
      ? new Map(prev).set(id, { ...prev.get(id)!, paging: (data.paging as string | null) ?? null })
      : prev));
  });

  const stop = (id: string) => {
    // Said at once, before the manager's own `stopping` event arrives -- of one running.
    setEngines((prev) => (prev.get(id)?.state === "failed" ? prev
      : new Map(prev).set(id, { ...prev.get(id)!, state: "stopping" })));
    api.stopEngine(id).catch((x) => {
      // Gone already: nothing to stop, and nothing to show.
      if (x.status === 404) setEngines((prev) => { const n = new Map(prev); n.delete(id); return n; });
      else setError(x.message);
    });
  };

  const ids = [...engines.keys()];
  const running = [...engines.values()].filter((e) => e.state !== "failed");
  const failed = [...engines.values()].filter((e) => e.state === "failed");
  return (
    <div className="engines">
      {error && <p className="error">{error} <button className="add" onClick={() => setError(null)}>×</button></p>}
      {(devices.length > 0 || host) && (
        <section className="card overview">
          {box?.software && (box.software.vllm || box.software.exllamav3) && (
            <p className="quiet" title="what the engines are built on, as capability levels: a development build of vLLM is said as the release it is built from">
              Engines run on {[box.software.vllm && `vLLM ${box.software.vllm}`,
                               box.software.exllamav3 && `exllamav3 ${box.software.exllamav3}`].filter(Boolean).join(" · ")}
            </p>
          )}
          {devices.map((d) => (
            <CardBar key={d.uuid} device={d} card={cards[d.uuid] ?? d.watch} usage={usage}
                     engines={engines} ids={ids}
                     link={box?.observations[`link:gpu${d.index}`] as Measured | undefined} />
          ))}
          {host && <HostBar host={host} usage={usage} engines={engines} ids={ids} />}
          {box && <DiskLine disk={box.cache_disk ? box.observations[box.cache_disk] as Measured | undefined : undefined}
                            onMeasured={setBox} onError={setError} />}
        </section>
      )}
      {failed.length > 0 && (
        <section className="card failedengines">
          <div className="cardhead">
            <h2 className="error">{failed.length === 1 ? "An engine failed" : `${failed.length} engines failed`}</h2>
            {failed.length > 1 && (
              <button className="add" onClick={() => failed.forEach((e) => stop(e.id))}
                      title="put every one of these records away: none is running">dismiss all</button>
            )}
          </div>
          <ul>
            {failed.map((e) => (
              <li key={e.id}>
                <span className="mono">{e.id}</span> · {e.intent ?? e.config} · {e.slot}
                <span className="error"> -- {e.failure_summary ?? (e as { error?: string }).error ?? "failed"}</span>{" "}
                <a className="quietlink" href={`#/engine/${encodeURIComponent(e.id)}`}>its log →</a>{" "}
                {/* Not running: nothing to stop, only a record to put away. */}
                <button className="add" onClick={() => stop(e.id)} title="put this record away: the engine is not running">dismiss</button>
              </li>
            ))}
          </ul>
        </section>
      )}
      <StartOne onError={setError} />
      {!running.length ? <p className="quiet">Nothing is running.</p> : (
        <table>
          <thead>
            <tr><th>engine</th><th>runs</th><th>slot</th><th>state</th>
              <th>started in</th><th>in flight</th><th /></tr>
          </thead>
          <tbody>
            {running.map((e) => (
              <tr key={e.id}>
                <td className="mono">
                  <i className="chip" style={{ background: colourOf(ids, e.id) }} />
                  <a className="quietlink" href={`#/engine/${encodeURIComponent(e.id)}`}>{e.id}</a>
                </td>
                <td>{e.intent ?? e.config}{e.trial ? <span className="tag">fit trial</span> : null}
                  {e.standby ? <span className="tag" title="the default model, kept ready: anything that needs its slot takes it at once">standby</span> : null}</td>
                <td>{e.slot}</td>
                <td><span className={`state ${e.state}`}>{e.state}</span>
                  {e.state === "starting" && e.downloading && (
                    <span className="quiet" title="it starts offline: what it reads is downloaded first"> · downloading {e.downloading}</span>
                  )}
                  {e.state === "starting" && quietly(usage[e.id]) && (
                    <span className="warn" title={quietly(usage[e.id])!}> · quiet {usage[e.id]!.quiet_seconds}s</span>
                  )}
                  {e.paging && <span className="paging" title={e.paging}> ⚠ paged to host RAM</span>}</td>
                <td>{e.startup_seconds ? `${e.startup_seconds.toFixed(0)}s` : "–"}</td>
                <td>{e.in_flight ?? 0}</td>
                <td><button disabled={e.state === "stopping"} onClick={() => stop(e.id)}>
                  {e.state === "stopping" ? "stopping…" : "stop"}</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

/** Start a model by hand, in a slot of its choosing: only what could start now -- a slot
 * one of its fits is for, free (a default model on standby gives way). */
function StartOne({ onError }: { onError: (e: string) => void }) {
  const [options, setOptions] = useState<Startable[]>([]);
  const [intent, setIntent] = useState("");
  const [slot, setSlot] = useState("");
  const load = useCallback(() => { api.startable().then(setOptions).catch(() => {}); }, []);
  useEffect(load, [load]);
  useEvents("engine.state", load);
  useEvents("fit.done", load);
  useEvents("intent.changed", load);
  useEvents("slots.changed", load);
  const chosen = options.find((o) => o.intent === intent) ?? options[0];
  const where = chosen?.slots.find((x) => (x.slot_id ?? "") === slot) ?? chosen?.slots[0];
  if (!options.length) return null;
  return (
    <section className="card startone">
      <span>Start</span>
      <select aria-label="model to start" value={chosen?.intent ?? ""}
              onChange={(e) => { setIntent(e.target.value); setSlot(""); }}>
        {options.map((o) => <option key={o.intent} value={o.intent}>{o.handle}{o.name !== o.handle ? ` (${o.name})` : ""}</option>)}
      </select>
      <span>in</span>
      <select aria-label="slot to start it in" value={where?.slot_id ?? ""} onChange={(e) => setSlot(e.target.value)}>
        {chosen?.slots.map((x) => <option key={x.slot_id ?? x.slot} value={x.slot_id ?? ""}>{x.slot}</option>)}
      </select>
      {where && <span className="quiet">runs {where.config}</span>}
      <Act className="primary" disabled={!chosen || !where}
           run={() => api.startIntent(chosen!.intent, where!.slot_id).then(load).catch((e) => onError(e.message))}>
        Start</Act>
    </section>
  );
}

/** A bar of segments, each a share of `total`, left to right. */
function Segments({ total, parts }: { total: number; parts: { key: string; gib: number; colour: string; label: string }[] }) {
  return (
    <div className="vram">
      {(() => {
        let left = 0;
        return parts.filter((p) => p.gib > 0.01).map((p) => {
          const style = { left: `${(left / total) * 100}%`, width: `${Math.min(p.gib / total, 1) * 100}%`,
                          background: p.colour };
          left += p.gib;
          return <div key={p.key} className="seg" style={style} title={`${p.label}: ${gib(p.gib)}`} />;
        });
      })()}
    </div>
  );
}

/** A rate measured of the box (`bandwidth_probe.py`), as the observations keep it. */
type Measured = { uva_gbps?: number; gbps?: number; direct?: boolean; observed_at: string };

/** The model cache's disk: what an expert cache's misses come from, past host RAM. */
function DiskLine({ disk, onMeasured, onError }: {
  disk?: Measured; onMeasured: (b: Box) => void; onError: (e: string) => void;
}) {
  const [note, setNote] = useState<string | null>(null);
  // Again, when asked: the disk changed, or is quiet now and the last reading was not.
  const again = () => api.measureBox().then((b) => {
    onMeasured(b);
    setNote(b.no_checkpoint_to_read ? "no checkpoint on the disk to read yet"
      : b.skipped_busy_gpus.length ? `links of GPU ${b.skipped_busy_gpus.join(", ")} kept: an engine is on them` : null);
  }).catch((e) => onError(e.message));
  return (
    <p className="cardbar quiet" title="read with O_DIRECT, once a fit or survey needed it: what experts on disk cost">
      <b>Model cache disk</b>{" "}
      {disk?.gbps != null
        ? `· ${disk.gbps} GB/s read${disk.direct ? "" : " (buffered: the page cache may flatter it)"}, measured ${new Date(disk.observed_at).toLocaleString()}`
        : "· not yet measured: a fit or survey that offloads experts measures it"}
      {" "}<Act className="add" title="measure the disk, and the links of cards no engine is on, again" run={again}>
        measure again</Act>
      {note && <span> · {note}</span>}
    </p>
  );
}

function CardBar({ device: d, card, usage, engines, ids, link }: {
  device: Device; card: Watched | null | undefined; usage: Record<string, Usage>;
  engines: Map<string, Engine>; ids: string[]; link?: Measured;
}) {
  const total = card?.total_gib ?? d.total_gib ?? 0;
  const parts = [...engines.values()].map((e) => ({
    key: e.id, gib: usage[e.id]?.vram[d.uuid] ?? 0, colour: colourOf(ids, e.id),
    label: `${e.intent ?? e.config} (${e.id})${usage[e.id]?.vram_source === "budget" ? ", its budget"
      : usage[e.id]?.vram_source === "starting" ? ", as much as it has taken while starting" : ""}`,
  }));
  const ours = parts.reduce((a, p) => a + p.gib, 0);
  const other = Math.max((card?.used_gib ?? 0) - ours, 0);
  return (
    <div className="cardbar">
      <p>
        <b>GPU {d.index}</b> <span className="quiet">{d.name}</span>
        {card && (
          <span className="stats quiet">
            {" "}· {gib(card.used_gib)} of {gib(total)} used
            {card.util_pct != null && ` · ${Math.round(card.util_pct)}% compute`}
            {card.power_w != null && ` · ${Math.round(card.power_w)} W`}
            {card.temp_c != null && ` · ${Math.round(card.temp_c)} °C`}
          </span>
        )}
        {link?.uva_gbps != null && (
          <span className="quiet" title="host RAM to this card, as an expert cache reads it (UVA): what each miss costs">
            {" "}· link {link.uva_gbps} GB/s</span>
        )}
      </p>
      <Segments total={total} parts={[...parts, { key: "other", gib: other, colour: "var(--muted)",
                                                  label: "other: the driver, other programs" }]} />
    </div>
  );
}

function HostBar({ host, usage, engines, ids }: {
  host: NonNullable<Host>; usage: Record<string, Usage>; engines: Map<string, Engine>; ids: string[];
}) {
  const total = host.limit_gib ?? host.total_gib;
  const parts = [...engines.values()].map((e) => ({
    key: e.id, gib: usage[e.id]?.host_gib ?? 0, colour: colourOf(ids, e.id),
    label: `${e.intent ?? e.config} (${e.id})`,
  }));
  const ours = parts.reduce((a, p) => a + p.gib, 0);
  const used = host.total_gib - host.available_gib;
  return (
    <div className="cardbar">
      <p><b>Host RAM</b> <span className="quiet">· {gib(used)} of {gib(total)} used
        {host.limit_gib ? " (the container's limit)" : ""} · engines {gib(ours)}</span></p>
      <Segments total={total} parts={[...parts, { key: "other", gib: Math.max(used - ours, 0),
                                                  colour: "var(--muted)", label: "other: everything else" }]} />
    </div>
  );
}
