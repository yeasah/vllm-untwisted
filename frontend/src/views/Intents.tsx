// What clients can ask for, what each needs, and what fitting found -- fits fetched when an
// intent is opened, and again whenever a fit of it finishes.
import { useCallback, useEffect, useState } from "react";
import { api, type CatalogueEntry, type Fit, type FitPreview, type Intent, type Loras, type FitNeed, type PreviousFit, type QueuedFit } from "../api/client";
import { useEvents } from "../api/events";
import { Act } from "../components/Act";
import { RunsAs } from "../components/RunsAs";
import { GridSlice, keptSlice } from "../components/PointGrid";
import { handleIssue, newModelInProgress, startNewModel } from "./Guide";
import { ItemsMet } from "../components/ItemsMet";
import { AttemptLine } from "../components/AttemptLine";
import { bucket } from "./Modes";
import { k, kvLabel } from "../names";
import type { PriorityItem } from "../components/PriorityList";

interface Requirements {
  quant: string;
  revision: string;
  at_least: { context: number; sequences: number; kv_reserve: number };
  at_most: { slowdown: number };
  exclude: Record<string, string[]>;
  prefer: string[];
  /** Its list: its own, or as its bounds say it. */
  priorities?: PriorityItem[];
  offload?: { gib: number; families: string[] };
  select?: Record<string, unknown> | null;
  features?: { tools?: boolean; reasoning?: boolean; vision?: boolean };
  speculator?: { method?: string; model?: string } | null;
  choose_speculator?: boolean;
}

/** What every fit of a model shares, as the Use pane says it: its use, what it does, and
 * whether it speculates. */
function usedAs(req: Requirements): string {
  const f = req.features ?? {};
  const does = [f.tools && "tools", f.reasoning && "reasoning", f.vision && "images"].filter(Boolean);
  const use = typeof req.select?.use === "string" ? req.select.use : null;
  const spec = req.speculator ? `speculator: ${req.speculator.method ?? "draft"}${req.speculator.model ? ` ${req.speculator.model}` : ""}`
    : req.choose_speculator ? "speculator: chosen by the fit" : null;
  return [use, does.length ? does.join(", ") : "text only", spec].filter(Boolean).join(" · ");
}

/** A slot's fit in a line: the highlights of what it kept -- quant, KV, context, and the KV
 * past it where that is much more, requests at once, performance, host RAM. */
export function fitSaid(f: Fit, req: Requirements | null): string {
  const kept = f.kept;
  if (!f.config || !kept) return f.unrenderable ? `out of its reach: ${f.unrenderable}` : "nothing fits";
  const q = kept.quant?.revision ? `${kept.quant.quant ?? req?.quant ?? ""}@${kept.quant.revision}`
    : req ? `${req.quant}@${req.revision}` : null;
  const ctx = kept.context ?? 0;
  const kv = kept.tokens && ctx && kept.tokens >= 1.5 * ctx ? `, ${k(kept.tokens)} tokens of KV` : "";
  const spec = kept.speculator ? kept.speculator.name ?? kept.speculator.method ?? "draft" : null;
  const perf = kept.slowdown != null || kept.speedup
    ? `${Math.round((1 - (kept.slowdown ?? 0)) * (kept.speedup ?? 1) * 100)}% of base`
      + (spec ? `, ${spec}${kept.speedup ? ` ${kept.speedup}×` : ""}` : "")
    : spec;
  return [q, `${kvLabel(kept.kv_cache_dtype ?? "auto")} KV`, `${k(ctx)} context${kv}`,
          `${kept.sequences ?? 1} at once`, perf,
          kept.offload_gib ? `${kept.offload_gib} GiB host RAM` : null].filter(Boolean).join(" · ");
}

/** Each slot's fit of a model, a line each, as the Models page lists it. */
function FitLines({ intent, req }: { intent: string; req: Requirements }) {
  const [fits, setFits] = useState<Fit[] | null>(null);
  const load = useCallback(() => { api.fits(intent).then(setFits).catch(() => setFits([])); }, [intent]);
  useEffect(load, [load]);
  useEvents("fit.done", ({ data }) => data.intent === intent && load());
  useEvents("intent.changed", load);
  if (!fits) return null;
  if (!fits.length) return <p className="quiet">not fitted</p>;
  const latest = [...new Map([...fits].sort((a, b) => a.fitted_at.localeCompare(b.fitted_at))
    .map((f) => [f.slot, f])).values()];
  return (
    <ul className="fitlines">
      {latest.map((f) => (
        <li key={f.slot_id ?? f.slot} className={f.stale.length ? "stale" : ""}
            title={f.stale.length ? `stale: ${f.stale.join("; ")}` : undefined}>
          <b>{f.slot}</b> · {fitSaid(f, req)}{f.stale.length ? " · stale" : ""}
        </li>
      ))}
    </ul>
  );
}

// Why a fit is wanted: never made, stale, or kept while something kept starts from being
// measured -- a failed download, cards held by something else.
const needLabel = (n: FitNeed) => n.why === "never fitted" ? "never fitted"
  : `${n.why === "stale" ? "stale" : "hindered"} on ${n.slots.join(", ")}`;

export function Intents() {
  const [intents, setIntents] = useState<Intent[] | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  // The default model (Settings), marked on its card.
  const [defaultId, setDefaultId] = useState<string>("");

  const load = useCallback(() => {
    api.intents().then(setIntents).catch((e) => setError(e.message));
    api.settings().then((s) => setDefaultId(s.default_intent)).catch(() => {});
  }, []);
  useEffect(load, [load]);
  useEvents("fit.done", load);
  // The intent being fitted now, if any: its fit button says so.
  const [fitting, setFitting] = useState<string | null>(null);
  useEffect(() => {
    api.currentFit().then((f) => setFitting(f && f.state === "running" ? f.intent : null)).catch(() => {});
  }, []);
  useEvents("fit.started", ({ data }) => setFitting(String(data.intent)));
  useEvents("fit.done", () => setFitting(null));
  // Made, changed or removed anywhere -- the guide, the CLI -- the list follows.
  useEvents("intent.changed", load);
  // What wants fitting, and what is queued to be: said on each card, and fitted all at once.
  const [needs, setNeeds] = useState<FitNeed[]>([]);
  const [queue, setQueue] = useState<QueuedFit[]>([]);
  const loadFits = useCallback(() => {
    api.fitsNeeded().then(setNeeds).catch(() => {});
    api.fitQueue().then(setQueue).catch(() => {});
  }, []);
  useEffect(loadFits, [loadFits]);
  useEvents("fit.done", loadFits);
  useEvents("fit.started", loadFits);
  useEvents("intent.changed", loadFits);
  useEvents("slots.changed", loadFits);
  useEvents("fit.queue", ({ data }) => { setQueue(data.queue as QueuedFit[]); api.fitsNeeded().then(setNeeds).catch(() => {}); });

  if (error) return <p className="error">{error}</p>;
  if (!intents) return <p className="quiet">Loading…</p>;
  return (
    <div className="cards">
      <div className="row">
        <AddNew />
        <a className="quietlink" href="#/regress">regression suite</a>
        {needs.length > 0 && (
          <Act run={() => api.fitAll().then(loadFits).catch((e) => setError(e.message))}
               title={needs.map((n) => `${n.handle}: ${needLabel(n)}`).join("\n")}>
            Fit all ({needs.length})</Act>
        )}
        {!intents.length && <span className="quiet">No models yet.</span>}
      </div>
      <AddFromConfig />
      {queue.length > 0 && (
        <p className="quiet queue">
          Queued to fit, in turn:{" "}
          {queue.map((q) => (
            <span key={q.id} className="pill">{q.name}{q.slots ? ` (${q.slots.length} slot${q.slots.length > 1 ? "s" : ""})` : ""}
              <button title="take it out of the queue" onClick={() => api.unqueueFit(q.id).catch((e) => setError(e.message))}>×</button>
            </span>
          ))}
        </p>
      )}
      {intents.map((i) => {
        const req = i.requirements as Requirements | null;
        return (
          <section key={i.id} className="card">
            <div className="cardhead">
              <h2 className="expander" onClick={() => setOpen(open === i.id ? null : i.id)}
                  title={open === i.id ? "fold it" : "its handle, name, modes and fits"}>
                <span className="chevron">{open === i.id ? "▾" : "▸"}</span>
                <span className="mono">{i.handle}</span>
                {i.name !== i.handle && <span className="quiet"> {i.name}</span>}
                {i.id === defaultId && <span className="tag" title="kept running whenever a slot that holds it is free (Settings)">default</span>}
                {(() => {
                  const need = needs.find((n) => n.intent === i.id);
                  const queued = queue.find((q) => q.intent === i.id);
                  if (queued) return <span className="tag" title="waiting its turn to be fitted">queued</span>;
                  return need ? <span className="tag warn" title={`fits wanted on ${need.slots.join(", ")}`}>
                    {needLabel(need)}</span> : null;
                })()}
              </h2>
              <span className="ops">
                {/* Fitting is the editor's last pane: opened from "edit", or followed here
                    while it runs (the user, 2026-12-30). */}
                {fitting === i.id && (
                  <a className="button acting" href={`#/fit/${encodeURIComponent(i.id)}`}
                     title="being fitted now: follow it"><span className="spinner" aria-hidden />fitting</a>
                )}
                {/* Stale, or never fitted: fitted again from here, or queued, without leaving. */}
                {req && fitting !== i.id && !queue.some((q) => q.intent === i.id)
                  && needs.some((n) => n.intent === i.id) && (
                  <Act title={`fit it again on every slot, or queue it behind the fit under way: ${needLabel(needs.find((n) => n.intent === i.id)!)}`}
                       run={() => api.fit(i.id, null, {}).then(loadFits).catch((e) => setError(e.message))}>
                    refit</Act>
                )}
                {req && i.model && (
                  <button onClick={() => editInGuide(i)}
                          title="every choice as it stands, and its fit: to change any of it, or fit it">edit</button>
                )}
                <Delete intent={i} onDeleted={load} />
              </span>
            </div>
            {/* What every fit shares, then each slot's in a line: what it keeps, not the
                list it was chosen by (the user, 2026-12-30). */}
            {req && <p>{usedAs(req)}</p>}
            {req ? <FitLines intent={i.id} req={req} /> : (
              <p className="quiet">
                {i.runs?.length
                  ? i.runs.map((r) => `${r.configuration}${r.slot ? ` in ${r.slot}` : " (by hand)"}`).join(", ")
                  : "nothing to run"}
              </p>
            )}
            {open === i.id && <Identity intent={i} onChanged={load} />}
            {open === i.id && i.model && <ModesEdit intent={i} onChanged={load} />}
            {open === i.id && (req ? <FitSummary intent={i.id} /> : (
              <>
                <p className="quiet">It runs {i.configuration ?? "a configuration"} as made by hand: it states no
                  requirements, so there is nothing to fit.</p>
                {i.configuration && <ConfigEdit config={i.configuration} />}
              </>
            ))}
          </section>
        );
      })}
    </div>
  );
}

/** "Add new model": straight to the guide -- or, with one part made there, asked whether to
 * resume it or start another, rather than landing in the old one unannounced. */
function AddNew() {
  const [asking, setAsking] = useState<string | null>(null);
  if (!asking) {
    return (
      <button className="primary" onClick={() => {
        const part = newModelInProgress();
        if (part) setAsking(part); else startNewModel();
      }}>Add new model</button>
    );
  }
  return (
    <span className="confirm">
      <span>One of {asking} is part made: </span>
      <button className="primary" onClick={() => { setAsking(null); window.location.hash = "#/new"; }}>resume it</button>
      <button onClick={() => { setAsking(null); startNewModel(); }}>start a new one</button>
      <button className="add" onClick={() => setAsking(null)}>cancel</button>
    </span>
  );
}

/** Open an intent in the guide, to change any of it: the guide is told, and shown. */
export function editInGuide(intent: Intent) {
  window.dispatchEvent(new CustomEvent("untwisted:edit-intent", { detail: intent }));
  window.location.hash = "#/edit";
}

/** What clients send for it, and what it is called: neither changes what was fitted. A
 * new handle retires the old one -- a client still sending it is told what it became --
 * unless it is kept working beside the new as an alias. */
function Identity({ intent, onChanged }: { intent: Intent; onChanged: () => void }) {
  const [handle, setHandle] = useState(intent.handle);
  const [name, setName] = useState(intent.name);
  const [alias, setAlias] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { setHandle(intent.handle); setName(intent.name); }, [intent.handle, intent.name]);
  const problem = handle !== intent.handle ? handleIssue(handle) : null;
  const changed = handle.trim() !== intent.handle || name.trim() !== intent.name;
  const save = () => api.patchIntent(intent.id, {
    ...(handle.trim() !== intent.handle ? { handle: handle.trim(), keep_old: alias ? "alias" : "retired" } : {}),
    ...(name.trim() !== intent.name ? { name: name.trim() } : {}),
  }).then(() => { setError(null); onChanged(); }).catch((e) => setError(e.message));
  return (
    <div className="identity">
      <div className="row">
        <label>Handle clients send
          <input value={handle} onChange={(e) => setHandle(e.target.value)} />
          {problem && <span className="hint warn">{problem}</span>}
        </label>
        <label>Name
          <input value={name} onChange={(e) => setName(e.target.value)} />
        </label>
        {handle.trim() !== intent.handle && (
          <label className="check">
            <input type="checkbox" checked={alias} onChange={(e) => setAlias(e.target.checked)} />
            keep {intent.handle} working too
          </label>
        )}
        <Act disabled={!changed || !!problem || !handle.trim()} run={save}>save</Act>
      </div>
      <FormerHandles intent={intent} onChanged={onChanged} />
      {error && <p className="error">{error}</p>}
    </div>
  );
}

/** Handles it had: an alias still answers for it; a retired one does not -- a client
 * sending it is told the handle it became. Either can be forgotten, which frees it. */
function FormerHandles({ intent, onChanged }: { intent: Intent; onChanged: () => void }) {
  const former = intent.former_handles ?? [];
  const forget = (h: string) => api.forgetHandle(h).then(onChanged).catch(() => {});
  const list = (kind: string) => former.filter((h) => h.kind === kind).map((h) => (
    <span key={h.handle} className="pill">{h.handle}
      <button onClick={() => forget(h.handle)} title="forget it: it no longer answers, nor says what it became">×</button>
    </span>
  ));
  return (
    <>
      {former.some((h) => h.kind === "alias") && (
        <p className="quiet formers">Also answers to: {list("alias")}</p>
      )}
      {former.some((h) => h.kind === "retired") && (
        <p className="quiet formers">Retired -- a client sending one is told it is now {intent.handle}: {list("retired")}</p>
      )}
    </>
  );
}

/** A hand-made configuration's file, opened to change it: what was pasted to make it is
 * what a quick test changes next. Saved in place -- the intent runs the new from its next
 * start. */
function ConfigEdit({ config }: { config: string }) {
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);
  if (text === null) {
    return (
      <p><button className="add" onClick={() => api.configYaml(config)
        .then((c) => { setText(c.content); setSaved(false); }).catch((e) => setError(e.message))}>
        edit its configuration</button>
        {error && <span className="error"> {error}</span>}
        {saved && <span className="note"> saved: it runs this from its next start</span>}</p>
    );
  }
  return (
    <div className="addconfig">
      <textarea className="mono" rows={14} value={text} onChange={(e) => setText(e.target.value)} />
      <div className="row">
        <Act className="primary" run={() => api.putConfigYaml(config, text)
          .then(() => { setText(null); setError(null); setSaved(true); }).catch((e) => setError(e.message))}>
          Save</Act>
        <button onClick={() => { setText(null); setError(null); }}>cancel</button>
        {error && <span className="error">{error}</span>}
      </div>
    </div>
  );
}

/** Where it has been fitted, in a line a slot: the detail is the fit page's. */
export function FitSummary({ intent }: { intent: string }) {
  const [fits, setFits] = useState<Fit[] | null>(null);
  const load = useCallback(() => { api.fits(intent).then(setFits).catch(() => setFits([])); }, [intent]);
  useEffect(load, [load]);
  useEvents("fit.done", ({ data }) => data.intent === intent && load());
  // How a fit is judged moves with its slot and its intent: a slot resized, a bound
  // changed, makes one stale -- said now, not at the next reload.
  useEvents("slots.changed", load);
  useEvents("intent.changed", load);
  if (!fits) return null;
  return (
    <p className="fitsummary">
      {fits.length === 0 ? <span className="quiet">Never fitted. </span> : fits.map((f) => (
        <span key={f.slot_id ?? f.slot}
              className={f.config ? (f.stale.length ? "stale" : f.degraded?.length ? "degraded" : "fitted") : "none"}
              title={[...f.stale.map((s) => `stale: ${s}`), ...(f.degraded ?? []).map((s) => `degraded: ${s}`),
                      ...f.improvable.map((s) => `a refit might do better: ${s}`)].join("\n") || undefined}>
          {f.slot}: {f.config ? (f.stale.length ? "stale" : f.degraded?.length ? "degraded" : "fitted") : "nothing fits"}
          {f.improvable.length > 0 ? " ·  could improve" : ""}
          {f.config && shortOf(f) ? ` · short of ${shortOf(f)}` : ""}
        </span>
      ))}
      <a className="quietlink" href={`#/fit/${encodeURIComponent(intent)}`}>details in its Fit pane →</a>
    </p>
  );
}

/** The intent's modes, each on or off -- the changes that leave what was fitted standing.
 * A mode's adapters take VRAM only through the largest rank and how many share a batch
 * (`fit.lora_outgrown`), so one that needs a larger rank than a fit was measured with, or
 * LoRA where the fit had none, would stale it: offered only through an edit and a refit. */
function ModesEdit({ intent, onChanged }: { intent: Intent; onChanged: () => void }) {
  const [modes, setModes] = useState<CatalogueEntry[]>([]);
  const [loras, setLoras] = useState<Loras | null>(null);
  const [fits, setFits] = useState<Fit[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState<string | null>(null);
  useEffect(() => {
    api.catalogue().then((c) => setModes(c.find((m) => m.name === intent.model)?.entries.mode ?? []))
      .catch(() => {});
    api.loras(intent.model!).then(setLoras).catch(() => {});
    api.fits(intent.id).then(setFits).catch(() => {});
  }, [intent.id, intent.model]);
  if (!modes.length) return null;
  const on = new Set((intent.modes ?? []).map((m) => m.id));
  const rank = (m: CatalogueEntry) => loras?.loras.find((l) => l.id === m.lora)?.rank ?? null;
  const fitted = fits.filter((f) => f.config_id);
  /** Why turning a mode on would stale a fit, or null. */
  const staling = (m: CatalogueEntry): string | null => {
    if (!m.lora || !fitted.length) return null;
    const r = rank(m);
    for (const f of fitted) {
      if (f.lora_rank == null) return `${f.slot} was fitted without LoRA`;
      if (r == null) return "its adapter's rank is not known yet";
      if (bucket(loras!.ranks, r) > f.lora_rank) return `${f.slot} was fitted for rank ${f.lora_rank}; it needs ${bucket(loras!.ranks, r)}`;
    }
    return null;
  };
  const toggle = (m: CatalogueEntry, want: boolean) => {
    const next = want ? [...on, m.id] : [...on].filter((x) => x !== m.id);
    setSaving(m.id);
    api.patchIntent(intent.id, { modes: next.map((mode) => ({ mode })) })
      .then(() => { setError(null); onChanged(); }).catch((e) => setError(e.message))
      .finally(() => setSaving(null));
  };
  return (
    <div className="modesedit">
      <p className="quiet">Modes -- changes here keep its fits; one that would not is offered through edit and a refit.</p>
      <div className="row">
        {modes.map((m) => {
          const why = on.has(m.id) ? null : staling(m);
          return (
            <label key={m.id} className="check" title={why ? `would stale its fit: ${why}` : undefined}>
              <input type="checkbox" checked={on.has(m.id)} disabled={!!why || saving !== null}
                     onChange={(e) => toggle(m, e.target.checked)} />
              {saving === m.id && <span className="spinner" aria-hidden />}{m.name}{m.lora && rank(m) != null ? <span className="quiet"> r{rank(m)}</span> : null}
            </label>
          );
        })}
      </div>
      {error && <p className="error">{error}</p>}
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
             : <span>delete {intent.handle}{intent.configuration ? ", its fits and the configuration it runs" : " and its fits"}? </span>}
      {!error && (
        <Act run={() => api.deleteIntent(intent.id).then(onDeleted)
                                 .catch((e) => setError(e.message))}>delete</Act>
      )}
      <button onClick={() => { setAsking(false); setError(null); }}>{error ? "ok" : "cancel"}</button>
    </span>
  );
}

/** A model from a configuration file, pasted: hand-made, run as written -- no requirements,
 * no fitting, no sizing beyond its slot's budget. You are on your own; it is what the CLI's
 * `untwisted add` and `intent add --configuration` do, in one step here. */
function AddFromConfig() {
  const [name, setName] = useState("");
  const [handle, setHandle] = useState("");
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [made, setMade] = useState<string | null>(null);
  const problem = handleIssue(handle);
  const add = async () => {
    setError(null);
    let config: { id: string } | null = null;
    try {
      config = await api.importConfig(name.trim(), text, "pasted on the Models page");
      await api.linkedIntent({ name: name.trim(), handle: handle.trim(), configuration: config.id });
      setMade(handle.trim()); setName(""); setHandle(""); setText("");
    } catch (e) {
      // The configuration alone is no use to anyone: taken out again.
      if (config) await api.deleteConfig(config.id).catch(() => {});
      setError((e as Error).message);
    }
  };
  return (
    <details className="card addconfig">
      <summary>Advanced: add a model from a configuration file</summary>
      <p className="quiet">
        A <span className="mono">vllm serve --config</span> file, run as written: nothing is fitted or checked
        beyond its slot's budget, and its options are yours to get right. Environment variables go in header
        lines, <span className="mono"># env: NAME=value</span>.
      </p>
      <div className="row">
        <label>Name<input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Coder (hand-made)" /></label>
        <label>Handle clients send<input value={handle} onChange={(e) => setHandle(e.target.value)} placeholder="e.g. coder-hand" />
          {handle && problem && <span className="hint warn">{problem}</span>}</label>
      </div>
      <textarea className="mono" rows={12} value={text} onChange={(e) => setText(e.target.value)}
                placeholder={"model: org/some-model\nrevision: 4.0bpw\nmax_model_len: 65536\nkv_cache_dtype: fp8"} />
      <div className="row">
        <Act disabled={!name.trim() || !handle.trim() || !!problem || !text.trim()} run={add}>Add model</Act>
        {made && <span className="note">Added {made}: it runs on demand, in any slot that takes it.</span>}
        {error && <span className="error">{error}</span>}
      </div>
    </details>
  );
}

/** How many of its priorities a fit falls short of, as said: "1 of 5", or "" for none. */
function shortOf(f: Fit): string {
  const items = f.items ?? [];
  const short = items.filter((m) => m.met === false).length;
  return short ? `${short} of ${items.filter((m) => m.met !== null).length}` : "";
}

/** An edit's list not yet saved, to say against each slot's fit (`ListDraft`); and whether
 * anything else changed, which only a refit can say. */
export interface ListDraft { priorities: unknown[]; floor_context: number | null; otherChanged: boolean }

export function Fits({ intent, draft }: { intent: string; draft?: ListDraft | null }) {
  const [fits, setFits] = useState<Fit[] | null>(null);
  // Each slot's fit chosen from again by the edit's list, no start.
  const [preview, setPreview] = useState<FitPreview[] | null>(null);
  const draftKey = draft ? JSON.stringify([draft.priorities, draft.floor_context]) : null;
  useEffect(() => {
    if (!draft) { setPreview(null); return; }
    const t = setTimeout(() => {
      api.previewFits(intent, { priorities: draft.priorities, floor_context: draft.floor_context })
        .then(setPreview).catch(() => setPreview(null));
    }, 200);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [intent, draftKey]);
  const load = useCallback(() => {
    api.fits(intent).then(setFits).catch(() => setFits([]));
  }, [intent]);
  useEffect(load, [load]);
  useEvents("fit.done", ({ data }) => data.intent === intent && load());
  // How a fit is judged moves with its slot and its intent: a slot resized, a bound
  // changed, makes one stale -- said now, not at the next reload.
  useEvents("slots.changed", load);
  useEvents("intent.changed", load);

  if (!fits) return <p className="quiet">Loading fits…</p>;
  if (!fits.length) return <p className="quiet">Never fitted.</p>;
  // The latest a slot: a slot made again, or the whole box before there were slots, would
  // otherwise list what an earlier fit found beside what the last one did.
  const latest = [...new Map([...fits].sort((a, b) => a.fitted_at.localeCompare(b.fitted_at))
    .map((f) => [f.slot, f])).values()];
  return (
    <>
      {latest.map((f) => (
        <div key={f.slot_id ?? f.slot} className="fit">
          <h3>{f.slot}: {f.config ?? "nothing fits"}</h3>
          {f.stale.map((s) => <p key={s} className="warn">stale: {s}</p>)}
          {(f.degraded ?? []).map((s) => <p key={s} className="warn">degraded, still run: {s}</p>)}
          {f.improvable.map((s) => <p key={s} className="note">a refit might do better: {s}</p>)}
          {f.unrenderable && <p className="note">out of its reach: {f.unrenderable}</p>}
          {f.config && (f.items ?? []).length > 0 && <ItemsMet items={f.items!} />}
          {/* Its starts, as the fit made them -- logs and configurations -- folded: what a
              fit that went unexpectedly is reviewed by (the user, 2026-12-30). */}
          {f.attempts.length > 0 && (
            <details className="starts">
              <summary className="quiet">its starts ({f.attempts.filter((a) => Number(a.n) > 0).length})</summary>
              <ol className="attempts">
                {f.attempts.map((a) => <AttemptLine key={String(a.n)} a={a} />)}
              </ol>
            </details>
          )}
          {f.previous && <SinceLast previous={f.previous} changes={f.changes ?? []} />}
          {draft && <WithChanges row={preview?.find((p) => p.slot_id === f.slot_id) ?? null}
                                 otherChanged={draft.otherChanged} />}
          {f.compromises.map((c) => <p key={c.detail} className="note">would fit with {c.detail}</p>)}
          {f.points.length > 0 && <GridSlice points={f.points} keep={keptSlice(f.kept)} />}
          {f.config && f.slot_id && <Preview intent={intent} slot={f.slot_id} />}
        </div>
      ))}
    </>
  );
}

/** An edit's list against a slot's fit, before it is saved: what the fit's own grid would
 * keep instead, in a line, and each item as it would be met, folded. No start: a refit makes
 * it real, and measures what this only predicts. */
function WithChanges({ row, otherChanged }: { row: FitPreview | null; otherChanged: boolean }) {
  return (
    <details className="withchanges">
      <summary className="note">
        with your changes:{" "}
        {!row ? "working it out…"
          : row.why ? row.why
          : row.changes.length ? row.changes.join(" · ") : "the same as it keeps"}
        {row?.beyond ? ` -- ${row.beyond}` : ""}
        {otherChanged ? " -- and your other changes need a refit to say" : ""}
      </summary>
      {row && row.items.length > 0 && <ItemsMet items={row.items} />}
    </details>
  );
}

/** What a refit changed, in a line -- and the fit it replaced, folded away: each priority as
 * it met the list now, and its starts. Out of the way of a page that says much already. */
function SinceLast({ previous, changes }: { previous: PreviousFit; changes: string[] }) {
  const when = new Date(previous.fitted_at).toLocaleString(undefined,
    { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  return (
    <details className="sincelast">
      <summary className="quiet">
        since the last fit ({when}): {changes.length ? changes.join(" · ") : "the same"}
      </summary>
      {previous.config ? <p className="quiet">it kept {previous.config}</p>
        : <p className="quiet">it kept nothing</p>}
      {previous.items.length > 0 && <ItemsMet items={previous.items} />}
      <ol className="attempts">
        {previous.attempts.map((a) => <AttemptLine key={String(a.n)} a={a} />)}
      </ol>
    </details>
  );
}

/** What a fit would start with in its slot -- its file and command, sized as if the slot
 * were free -- read from the cache, starting nothing: asked for the first time it is opened,
 * and folded by its triangle like any other. */
function Preview({ intent, slot }: { intent: string; slot: string }) {
  const [shown, setShown] = useState<{ config_yaml: string; command: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [asked, setAsked] = useState(false);
  const opened = (e: React.SyntheticEvent<HTMLDetailsElement>) => {
    if (!e.currentTarget.open || asked) return;
    setAsked(true);
    api.previewFit(intent, slot).then(setShown)
      .catch((x) => { setError(x.message); setAsked(false); });
  };
  return (
    <details className="preview" onToggle={opened}>
      <summary className="quiet">what it would start with, as if its slot were free</summary>
      {shown ? <RunsAs config={shown.config_yaml} command={shown.command} />
        : error ? <p className="error">{error}</p>
        : <p className="quiet"><span className="spinner" aria-hidden />reading it…</p>}
    </details>
  );
}


/** The quant an intent serves: one exactly, or the rule that chooses it -- whose quant and
 * revision are only where it started, and say nothing of what it allows. */
export function quantOf(req: { quant: string; revision: string; select?: Record<string, unknown> | null }): string {
  const sel = req.select;
  if (!sel) return `${req.quant}@${req.revision}`;
  const family = typeof sel.family === "string" ? sel.family.toUpperCase() : null;
  const lines = Array.isArray(sel.quants) ? ` (${sel.quants.length} quant line${sel.quants.length > 1 ? "s" : ""})` : "";
  if (sel.by === "bits") {
    const floor = Number(sel.min_bits ?? 0);
    return `${family ?? req.quant}${lines} at ${floor ? `${floor} bpw or more` : "any bit rate"}`;
  }
  const limits = Array.isArray(sel.limits) ? sel.limits.length : 0;
  return `${family}${lines} by quality evals (${sel.use ?? "agentic"}, ranked by ${sel.rank_by ?? "kld"}`
    + (limits ? `, ${limits} limit${limits > 1 ? "s" : ""}` : "") + ")";
}

