// Fitting one intent: the editor's last pane (`FitPanel`), where making a model ends and
// an existing one is opened (the user, 2026-12-30) -- `#/fit/<intent id>` only leads there.
// A fit started or cancelled, its progress slot by slot as it happens -- read back whole
// for a page opened part way through (`GET /api/fit`) -- and what each slot's fit found.
import { useCallback, useEffect, useState } from "react";
import { api, type Bounds, type Intent, type Point, type SlotInfo, type QueuedFit, type Learned } from "../api/client";
import { useEvents } from "../api/events";
import { CancelFit } from "../components/CancelFit";
import { RunsAs } from "../components/RunsAs";
import { Act } from "../components/Act";
import { PointGrid } from "../components/PointGrid";
import { k, kvLabel, listSaid } from "../names";
import type { PriorityItem } from "../components/PriorityList";
import { FIT_NOW } from "./Guide";
import { Fits, editInGuide, quantOf, type ListDraft } from "./Intents";

interface FitEvent { type: string; data: Record<string, unknown> }

function intentId(): string | null {
  const parts = window.location.hash.replace(/^#\/?/, "").split("/");
  return parts[0] === "fit" && parts[1] ? decodeURIComponent(parts[1]) : null;
}

/** `#/fit/<intent id>`, as the top bar's fit under way, "save and fit" and older links
 * name it: the intent opened in the editor, on its Fit pane. */
export function FitView() {
  useEffect(() => {
    const follow = () => {
      const id = intentId();
      if (!id) return;
      api.intents().then((all) => {
        const intent = all.find((i) => i.id === id);
        if (intent) editInGuide(intent);
        else window.location.hash = "#/models";
      }).catch(() => { window.location.hash = "#/models"; });
    };
    follow();
    window.addEventListener("hashchange", follow);
    return () => window.removeEventListener("hashchange", follow);
  }, []);
  return <p className="quiet">Opening its fit…</p>;
}

/** An intent's fitting, in the editor's Fit pane. `saveFirst`: the editor's unsaved
 * changes, saved before the fit starts -- a fit runs on the intent as saved. */
export function FitPanel({ id, saveFirst, draft }: {
  id: string;
  saveFirst?: (() => Promise<unknown>) | null;
  /** The editor's list not yet saved, said against each slot's fit (`Fits`). */
  draft?: ListDraft | null;
}) {
  // Every arrival, even at the pane already open: "save and fit" of the intent it shows.
  const [arrived, setArrived] = useState(0);
  useEffect(() => {
    const onHash = () => setArrived((n) => n + 1);
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const [intent, setIntent] = useState<Intent | null>(null);
  const [slots, setSlots] = useState<SlotInfo[]>([]);
  // Advanced: slots left out of "every slot", and what a slot may spend.
  const [excluded, setExcluded] = useState<string[]>([]);
  const [limit, setLimit] = useState("");
  const [confirms, setConfirms] = useState("");
  const [events, setEvents] = useState<FitEvent[]>([]);
  // The fit running now, whichever intent's: one at a time on the manager.
  const [running, setRunning] = useState<{ intent: string; name: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [refresh, setRefresh] = useState(0);
  // Its place in the queue, while it waits behind another fit.
  const [queuedAt, setQueuedAt] = useState<number | null>(null);

  const load = useCallback(() => {
    if (!id) return;
    setError(null);
    api.intents().then((all) => setIntent(all.find((i) => i.id === id) ?? null)).catch((e) => setError(e.message));
    api.slotList().then((s) => setSlots(s.filter((x) => !x.unusable))).catch(() => {});
    // This intent's place in the queue, as the manager has it: not another page's -- one
    // queued there left every other intent's page unable to queue (the user, 2026-12-14).
    api.fitQueue().then((q) => {
      const at = q.findIndex((x) => x.intent === id);
      setQueuedAt(at < 0 ? null : at + 1);
    }).catch(() => setQueuedAt(null));
    api.currentFit().then((log) => {
      setRunning(log && log.state === "running" ? { intent: log.intent, name: log.name } : null);
      if (log && log.state === "running" && log.intent === id) setAsked(false);
      setEvents(log && log.intent === id ? log.events : []);
    }).catch(() => {});
  }, [id]);
  useEffect(load, [load]);
  // Arrived from "create and fit": start it, here, where how it goes is shown.
  useEffect(() => {
    if (!id) return;
    let asked: string | null = null;
    try { asked = sessionStorage.getItem(FIT_NOW); } catch { /* nothing asked */ }
    if (asked !== id) return;
    try { sessionStorage.removeItem(FIT_NOW); } catch { /* fine */ }
    start();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, arrived]);

  useEvents("fit.", ({ type, data }) => {
    if (type === "fit.started") {
      setRunning({ intent: String(data.intent), name: String(data.name) });
      if (data.intent === id) setAsked(false);
    }
    if (type === "fit.done") { setRunning(null); setRefresh((r) => r + 1); setCancelling(false); }
    if (data.intent !== id) return;
    setEvents((evs) => (type === "fit.started" ? [{ type, data }] : [...evs, { type, data }]));
  });

  // Asked for and not yet begun -- or ended: the buttons say so until the stream does.
  const [asked, setAsked] = useState(false);
  useEvents("fit.queue", ({ data }) => {
    const at = (data.queue as QueuedFit[]).findIndex((q) => q.intent === id);
    setQueuedAt(at < 0 ? null : at + 1);
  });
  const [cancelling, setCancelling] = useState(false);
  const start = async () => {
    setError(null);
    setAsked(true);
    try {
      const r = await api.fit(id!, null, {
        exclude_slots: excluded,
        limit: limit.trim() ? Number(limit) : null,
        confirms: confirms.trim() ? Number(confirms) : null,
      }) as { queued?: number };
      if (r?.queued) { setQueuedAt(r.queued); setAsked(false); }
      // Begun: what is running, as the manager says -- a start made as the page arrived
      // ("save and fit now") can begin before its stream is followed, and the page would
      // offer "fit again" through the whole fit.
      else load();
    } catch (e) { setError((e as Error).message); setAsked(false); }
  };

  if (!intent) return error ? <p className="error">{error}</p> : <p className="quiet">Loading…</p>;
  const req = intent.requirements as Parameters<typeof quantOf>[0] & Bounds & {
    offload?: { gib: number; families: string[] };
    priorities?: PriorityItem[];
  } | null;
  const mine = running?.intent === id;
  const other = running && !mine ? running.name : null;
  const slotNames = [...new Set(events.filter((e) => e.data.slot).map((e) => String(e.data.slot)))];
  // Something to accept: a start in the slot being measured that got as far as loading, and
  // said what it held -- what `fit._accepted` keeps. Before one, accepting keeps nothing.
  const measuring = [...slotNames].reverse().find((n) => !events.some((e) => e.type === "fit.slot" && e.data.slot === n));
  const acceptable = !!measuring && events.some((e) => e.type === "fit.attempt" && e.data.slot === measuring
    && e.data.config_id && e.data.context && (e.data.tokens || e.data.could_hold));

  return (
    <div className="fitview">
      <section className="card">
        {req && (
          <p>As saved: {quantOf(req)} · {listSaid(req.priorities)}
            {intent.modes?.length ? ` · modes ${intent.modes.map((m) => m.as).join(", ")}` : ""}</p>
        )}
        <div className="row">
          {mine ? (
            cancelling ? <button disabled><span className="spinner" aria-hidden />Cancelling…</button>
              : <CancelFit label="Cancel the fit" onCancel={() => setCancelling(true)} />
          ) : null}
          {mine ? (
            acceptable ? (
              <Act title="stop fitting the slot it is measuring, and keep the best start so far -- short of the bounds, as a degraded fit that still runs; the fit goes on to its next slot"
                   run={() => api.acceptFit().catch((e) => setError(e.message))}>
                Accept the best so far, degraded</Act>
            ) : null
          ) : (
            <Act className="primary" disabled={!req || queuedAt !== null} busy={asked}
                 run={saveFirst ? () => saveFirst() : start}
                 title={saveFirst ? "a fit runs on the model as saved: your changes are saved first" : undefined}>
              {asked ? "Starting…" : saveFirst ? "Save and fit" : other ? "Queue the fit"
                : events.length ? "Fit again" : "Fit"}
            </Act>
          )}
          {other && queuedAt === null && <span className="quiet">a fit of {other} is running: this one would wait its turn</span>}
          {queuedAt !== null && <span className="quiet">queued, {queuedAt === 1 ? "next" : `number ${queuedAt}`} in line, behind a fit of {other ?? "another model"}</span>}
        </div>
        <details className="advanced">
          <summary>
            Advanced{excluded.length ? ` -- leaving out ${excluded.join(", ")}` : ""}
            {limit || confirms ? " -- starts capped" : ""}
          </summary>
          <p className="quiet">
            A fit tries every slot that could hold it -- one whose weights alone would not fit is passed
            over without a start. Leave a slot out here only to keep it out of this fit.
          </p>
          <div className="row">
            <span className="quiet">Slots:</span>
            {slots.map((s) => (
              <label key={s.id} className="check">
                {/* Fixed only for the fit under way: one to queue takes its own. */}
                <input type="checkbox" checked={!excluded.includes(s.name)} disabled={mine || queuedAt !== null}
                       onChange={(e) => setExcluded(e.target.checked ? excluded.filter((x) => x !== s.name)
                                                                     : [...excluded, s.name])} />
                {s.name}
              </label>
            ))}
          </div>
          <div className="row">
            <label>Most starts to find a first fit, a slot
              <input value={limit} placeholder="every candidate" onChange={(e) => setLimit(e.target.value)} />
              <span className="hint">each KV type it could use, most precise first, until one holds</span>
            </label>
            <label>Most starts confirming what it predicts, a slot
              <input value={confirms} placeholder="2" onChange={(e) => setConfirms(e.target.value)} />
              <span className="hint">0 keeps the first that holds, unconfirmed choices left unmade</span>
            </label>
          </div>
        </details>
        {!req && <p className="warn">It states no requirements: nothing to fit.</p>}
        {error && <p className="error">{error}</p>}
      </section>

      {events.length > 0 && (
        <section className="card">
          <h2>{mine ? "Fitting…" : "The last fit"}</h2>
          {(() => {
            // Planning first -- which can read every quant's facts -- said until it is done.
            const planning = [...events].reverse().find((e) => e.type === "fit.planning");
            return mine && planning && !events.some((e) => e.type === "fit.planned")
              ? <p className="quiet"><span className="spinner" /> {String(planning.data.detail)}…</p> : null;
          })()}
          {slotNames.map((name) => <SlotProgress key={name} slot={name} events={events.filter((e) => e.data.slot === name)} />)}
          {events.filter((e) => e.type === "fit.done").map((e, i) => {
            const kept = (e.data.fitted as string[] | undefined)?.length;
            return (
              <p key={i} className={e.data.error ? "error" : "quiet"}>
                {e.data.cancelled ? "Cancelled." : e.data.error ? `Failed: ${String(e.data.error)}`
                  : kept ? `Kept ${(e.data.fitted as string[]).join(", ")}.` : "Nothing kept."}
                {/* Short of what it asks, or stopped: what it asks is the next thing to change. */}
                {(e.data.cancelled || e.data.error || !kept) && intent && (
                  <button onClick={() => editInGuide(intent)}>Edit the model</button>
                )}
              </p>
            );
          })}
        </section>
      )}

      <section className={`card ${mine ? "inert" : ""}`}>
        <h2>What fitting has found</h2>
        {mine && <p className="note">A fit is under way: this is what the last one found, until it finishes.</p>}
        <Fits key={refresh} intent={id} draft={draft} />
      </section>

      {intent.model && <LearnedFacts key={`learned-${refresh}`} model={intent.model} />}
    </div>
  );
}

/** What fits learned of the model and act on now -- KV types and quants ruled out, each
 * backend's cost -- with a way to forget any of it: what was learned wrongly (a full disk
 * read as two KV types refused) is otherwise believed until the software changes. */
function LearnedFacts({ model }: { model: string }) {
  const [known, setKnown] = useState<Learned | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.learned(model).then(setKnown).catch((e) => setError(e.message)); }, [model]);
  const forget = (what: { key?: string; kind?: "backend" }) =>
    api.forgetLearned(model, what).then(setKnown).catch((e) => setError(e.message));
  if (error) return <section className="card"><p className="error">{error}</p></section>;
  if (!known) return null;
  const where = (s: { software: string | null; hardware: string | null }) =>
    [s.hardware, s.software].filter(Boolean).join(", ");
  const nothing = !known.refused.length && !known.backend.length;
  return (
    <section className="card">
      <h2>What fits have learned of {known.model}</h2>
      {nothing ? <p className="quiet">Nothing: no KV type or quant ruled out, no backend's cost measured.</p> : <>
        <p className="quiet">
          Acted on by every fit of this model on the same software and kind of card. Forget what is wrong,
          and the next fit finds out again.
        </p>
        <ul className="learned">
          {known.refused.map((r) => (
            <li key={`${r.key}-${where(r)}`}>
              <b>{r.kind === "quant" ? `${r.what}: its weights do not load` : `${r.what} KV refused`}</b>
              <span className="quiet"> -- {r.why} ({where(r)})</span>{" "}
              <Act className="add" run={() => forget({ key: r.key })}>forget</Act>
            </li>
          ))}
          {known.backend.map((b) => (
            <li key={`backend-${where(b)}`}>
              <b>{Object.keys(b.costs ?? {}).length ? "backend costs" : "attention backends"}</b>{" "}
              {/* Each KV type with its backend, a cost where one was measured: a fit that saw
                  backends but measured no cost said nothing before. */}
              {[...new Set([...Object.keys(b.costs ?? {}), ...Object.keys(b.backends ?? {})])]
                .map((d) => `${d}${b.costs?.[d] != null ? ` ${b.costs[d]} GiB` : ""}`
                  + (b.backends?.[d] ? ` (${b.backends[d]})` : "")).join(", ")}
              {/* With a drafter, what its backend costs besides: kept apart, as engines
                  without one do not pay it. */}
              {Object.keys(b.draft_costs ?? {}).length > 0 && <>; with a drafter{" "}
                {Object.entries(b.draft_costs!).map(([d, g]) => `${d} ${g} GiB`).join(", ")}</>}
              {/* What a speculator's backends would not take, or were given unforced:
                  chosen before a start, not found again at one. */}
              {(b.speculation?.triton_refused ?? []).length > 0 &&
                <>; Triton refuses the target with {b.speculation!.triton_refused!.join(", ")}</>}
              {Object.entries(b.speculation?.drafters ?? {}).map(([d, m]) => (
                <span key={d}>; drafter {d}:{" "}
                  {[...Object.entries(m.seen ?? {}).map(([t, be]) => `${t} on ${be} unforced`),
                    ...(m.refused ?? []).map((t) => `Triton refuses it with ${t}`)].join(", ")}</span>
              ))}
              <span className="quiet"> ({where(b)})</span>{" "}
              <Act className="add" run={() => forget({ kind: "backend" })}>forget</Act>
            </li>
          ))}
        </ul>
        <Act run={() => forget({})}>Forget all of it</Act>
      </>}
    </section>
  );
}

/** One slot of a fit as it goes: each start and what it found, the grid it predicts, and
 * how the slot ended. */
function SlotProgress({ slot, events }: { slot: string; events: FitEvent[] }) {
  // A start is said twice -- starting, then how it went: the latest word on each.
  const attempts = new Map<number, Record<string, unknown>>();
  for (const e of events) if (e.type === "fit.attempt") attempts.set(Number(e.data.n), e.data);
  const points = [...events].reverse().find((e) => e.type === "fit.points")?.data.points as Point[] | undefined;
  const ended = [...events].reverse().find((e) => e.type === "fit.slot")?.data;
  return (
    <div className="fit">
      <h3>{slot}{ended ? `: ${ended.outcome === "fits" ? `kept ${String(ended.config)}` : String(ended.outcome)}` : "…"}</h3>
      {ended?.detail && ended.outcome !== "fits" ? <p className="quiet">{String(ended.detail)}</p> : null}
      {/* Nothing met the bounds: what would, said here too -- where the fit was watched, and
          beside the way to change them -- not only in what fitting has found, below. */}
      {((ended?.compromises as { detail: string }[] | undefined) ?? []).map((c) => (
        <p key={c.detail} className="note">would fit with {c.detail}</p>
      ))}
      <ol className="attempts">
        {[...attempts.values()].map((a) => <AttemptLine key={String(a.n)} a={a} />)}
      </ol>
      {points && points.length > 0 && (
        <details>
          <summary>what it predicts from that</summary>
          <PointGrid points={points.filter((p) => !p.quant || p.quant === points.find((x) => x.measured)?.quant)} />
        </details>
      )}
    </div>
  );
}

interface SpecPoint { fill: number; tokens_per_s: number | null; mean_accepted: number | null;
                     sample?: string }
interface Speculation { shallow: SpecPoint; deep: SpecPoint | null; collapses?: boolean;
                        /** Scheduled off at every batch: plain decode, its drafter loaded. */
                        off?: boolean }

/** What a start's speculator did: its rate and the tokens a step it kept, at no context and
 * at depth (`speculation.probe`). */
function SpeculationLine({ s }: { s: Speculation }) {
  const at = (p: SpecPoint, where: string) => `${p.tokens_per_s ?? "?"} tok/s`
    + (p.mean_accepted != null ? `, ${p.mean_accepted} a step` : "") + ` ${where}`;
  return (
    <span className={s.collapses ? "warn" : "quiet"}
          title={"decoding with its speculator, as the fit probed it once started"
            + [s.shallow, s.deep].filter((p): p is SpecPoint => !!p?.sample)
              .map((p) => `\n\nat ${k(p.fill)}: ${p.sample}…`).join("")}>
      {" "}· {s.off ? "plain decode, its speculator scheduled off" : "speculating"}: {at(s.shallow, "at no context")}
      {s.deep ? `; ${at(s.deep, `at ${k(s.deep.fill)}`)}` : ""}
    </span>
  );
}

/** One start of a fit: what it was and how it went -- and, once stopped, its engine's last
 * lines, the only place why it came up short is often said. */
function AttemptLine({ a }: { a: Record<string, unknown> }) {
  const [open, setOpen] = useState<"log" | "config" | null>(null);
  const log = (a.log as string[] | undefined) ?? [];
  const config = a.config_yaml as string | undefined;
  const flip = (what: "log" | "config") => setOpen(open === what ? null : what);
  return (
    <li className={String(a.outcome)}>
      {a.quant ? `${String(a.quant)}${a.kv_cache_dtype ? " · " : ""}` : ""}
      {a.kv_cache_dtype ? `${kvLabel(String(a.kv_cache_dtype))} KV` : ""}
      {a.backend ? <span className="quiet" title="the attention backend its log says it got"> ({String(a.backend)})</span> : null}
      {a.context ? ` at ${k(Number(a.context))}` : ""}: <b>{String(a.outcome)}</b>
      {a.detail ? ` -- ${String(a.detail)}` : ""}
      {a.speculation ? <SpeculationLine s={a.speculation as Speculation} /> : null}
      {/* Under way: its engine's own page, with the log as it is written. */}
      {a.outcome === "starting" && a.run_id ? (
        <a className="quietlink" href={`#/engine/${encodeURIComponent(String(a.run_id))}`}> its engine →</a>
      ) : null}
      {log.length > 0 && (
        <button className="add" onClick={() => flip("log")}>{open === "log" ? "hide log" : "log"}</button>
      )}
      {config && (
        <button className="add" onClick={() => flip("config")}>{open === "config" ? "hide config" : "config"}</button>
      )}
      {open === "log" && <pre className="enginelog">{log.join("\n")}</pre>}
      {open === "config" && <RunsAs config={config!} command={String(a.command ?? "")} />}
    </li>
  );
}

