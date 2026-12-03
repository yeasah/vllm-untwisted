// From what someone wants to an intent a slot can serve (docs/design.md, "Bounds and
// priorities"). One survey -- a single measured start -- predicts everything the slot can do
// with the model; every change to the bounds after that is arithmetic on the manager, so
// the feasible zone and the choice follow the controls as they move. When nothing is
// feasible, the compromises are offered as buttons that make them.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api, type BoxSlot, type Bounds, type CatalogueModel, type Compromise, type Evaluation,
  type FactsSummary, type Features, type Revisions, type Survey,
} from "../api/client";
import { useEvents } from "../api/events";
import { PointGrid } from "../components/PointGrid";

const KV_DTYPES = ["auto", "fp8", "nvfp4", "turboquant_4bit_nc"];
const PRIORITIES = ["performance", "kv_precision", "context"] as const;
const CONTEXTS = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];

const k = (n: number) => (n >= 1024 * 1024 ? `${n / 1024 / 1024}M` : `${Math.round(n / 1024)}K`);

export function Guide() {
  // -- what ---------------------------------------------------------------------------
  const [catalogue, setCatalogue] = useState<CatalogueModel[]>([]);
  const [model, setModel] = useState("");
  const [quant, setQuant] = useState("");
  const [revisions, setRevisions] = useState<Revisions | null>(null);
  const [revision, setRevision] = useState("");
  const [facts, setFacts] = useState<FactsSummary | null>(null);
  const [features, setFeatures] = useState<Features>({ tools: false, reasoning: false, vision: false });
  const [offloadGib, setOffloadGib] = useState(16);
  // -- where --------------------------------------------------------------------------
  const [slots, setSlots] = useState<BoxSlot[]>([]);
  const [slot, setSlot] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.catalogue().then(setCatalogue).catch((e) => setError(e.message));
    api.box().then((b) => {
      setSlots(b.slots);
      setSlot((s) => s || b.slots[0]?.name || "");
    }).catch((e) => setError(e.message));
  }, []);

  const quants = catalogue.find((m) => m.name === model)?.entries.quant ?? [];
  useEffect(() => {
    setRevisions(null);
    setRevision("");
    if (!model || !quant) return;
    api.revisions(model, quant).then((r) => {
      setRevisions(r);
      setRevision(r.revisions.find((x) => x.cached)?.revision ?? r.revisions[0]?.revision ?? "");
    }).catch((e) => setError(e.message));
  }, [model, quant]);

  useEffect(() => {
    setFacts(null);
    if (!revisions || !revision) return;
    api.facts(revisions.repo, revision).then((f) => setFacts(f.summary))
      .catch((e) => setError(e.message));
  }, [revisions, revision]);

  const moe = !!facts?.experts;
  const maxContext = facts?.max_position_embeddings ?? 131072;

  // -- the bounds being explored --------------------------------------------------------
  const [bounds, setBounds] = useState<Bounds>({
    at_least: { context: 32768, sequences: 1, kv_reserve: 1 },
    at_most: { slowdown: 0.1 },
    exclude: {},
    prefer: ["kv_precision"],
  });

  const requirements = () => ({
    quant, revision, ...bounds,
    features: { ...features, max_pixels: null },
    offload: moe && offloadGib > 0 ? { gib: offloadGib, families: ["experts"] }
                                    : { gib: 0, families: [] },
  });

  // -- the survey -----------------------------------------------------------------------
  const [survey, setSurvey] = useState<Survey | null>(null);
  const [progress, setProgress] = useState<string[]>([]);
  const surveyId = useRef<string | null>(null);

  const startSurvey = async () => {
    setError(null);
    setProgress([]);
    setSurvey(null);
    setEvaluation(null);
    try {
      const started = await api.startSurvey({ model, slot, requirements: requirements() });
      surveyId.current = started.id;
      setSurvey({ id: started.id, state: "running", model, slot: started.slot, error: null,
                  attempts: [] });
    } catch (e) {
      setError((e as Error).message);
    }
  };

  useEvents("fit.attempt", ({ data }) => {
    if (data.intent !== surveyId.current) return;
    const what = `${data.kv_cache_dtype} at ${k(Number(data.context ?? bounds.at_least.context))}`;
    setProgress((p) => [...p, data.outcome === "starting" ? `${what}: starting`
                                                            : `${what}: ${data.outcome} -- ${data.detail}`]);
  });
  useEvents("survey.done", ({ data }) => {
    if (data.id !== surveyId.current) return;
    api.survey(String(data.id)).then(setSurvey).catch((e) => setError(e.message));
  });

  // -- evaluation, on every change once there is a survey ------------------------------
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const evaluate = useCallback((b: Bounds) => {
    if (!survey || survey.state !== "done") return;
    api.evaluate(survey.id, b).then(setEvaluation).catch((e) => setError(e.message));
  }, [survey]);
  useEffect(() => {
    const t = setTimeout(() => evaluate(bounds), 120);
    return () => clearTimeout(t);
  }, [bounds, evaluate]);

  const set = (change: (b: Bounds) => Bounds) => setBounds((b) => {
    const next = change(structuredClone(b));
    next.at_least.kv_reserve = Math.min(Math.max(next.at_least.kv_reserve, 1), next.at_least.sequences);
    return next;
  });

  const apply = (c: Compromise) => set((b) => {
    if (c.bound === "slowdown") b.at_most.slowdown = Number(c.to);
    if (c.bound === "context") b.at_least.context = Number(c.to);
    if (c.bound === "kv_reserve") b.at_least.kv_reserve = Number(c.to);
    if (c.bound === "exclude") {
      b.exclude.kv_cache_dtype = (b.exclude.kv_cache_dtype ?? []).filter((d) => d !== c.with);
    }
    return b;
  });

  // -- keeping it as an intent -----------------------------------------------------------
  const [name, setName] = useState("");
  const [handle, setHandle] = useState("");
  const [saved, setSaved] = useState<string | null>(null);
  const save = async (andFit: boolean) => {
    setError(null);
    try {
      const intent = await api.createIntent({ name, handle, model, requirements: requirements() });
      setSaved(intent.name);
      if (andFit) await api.fit(intent.id, slot || null);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const contextChoices = useMemo(
    () => CONTEXTS.filter((c) => c <= maxContext).concat(
      CONTEXTS.includes(maxContext) ? [] : [maxContext]),
    [maxContext]);
  const excluded = bounds.exclude.kv_cache_dtype ?? [];

  return (
    <div className="guide">
      {error && <p className="error">{error}</p>}

      <section className="card">
        <h2>1 · What</h2>
        <div className="row">
          <label>Model
            <select value={model} onChange={(e) => { setModel(e.target.value); setQuant(""); }}>
              <option value="">choose…</option>
              {catalogue.map((m) => <option key={m.id}>{m.name}</option>)}
            </select>
          </label>
          <label>Quant
            <select value={quant} onChange={(e) => setQuant(e.target.value)} disabled={!model}>
              <option value="">choose…</option>
              {quants.map((q) => <option key={q.id}>{q.name}</option>)}
            </select>
          </label>
          <label>Revision
            <select value={revision} onChange={(e) => setRevision(e.target.value)} disabled={!revisions}>
              {revisions?.revisions.map((r) => (
                <option key={r.revision} value={r.revision}>
                  {r.revision}{r.cached ? "" : " (not downloaded)"}
                </option>
              ))}
            </select>
          </label>
        </div>
        {facts && (
          <p className="quiet">
            {facts.architecture} · {facts.weights_gib} GiB of weights
            {facts.experts ? ` · MoE, ${facts.experts_per_token} of ${facts.experts} experts a token` : " · dense"}
            {facts.max_position_embeddings ? ` · up to ${k(facts.max_position_embeddings)} context` : ""}
          </p>
        )}
        <div className="row">
          {(["tools", "reasoning", "vision"] as const).map((f) => (
            <label key={f} className="check">
              <input type="checkbox" checked={features[f]}
                     onChange={(e) => setFeatures({ ...features, [f]: e.target.checked })} /> {f}
            </label>
          ))}
          {moe && (
            <label>Host RAM for experts (GiB)
              <input type="number" min={0} value={offloadGib}
                     onChange={(e) => setOffloadGib(Number(e.target.value))} />
            </label>
          )}
        </div>
      </section>

      <section className="card">
        <h2>2 · Where</h2>
        <div className="row">
          <label>Slot
            <select value={slot} onChange={(e) => setSlot(e.target.value)}>
              {slots.map((s) => (
                <option key={s.name} value={s.id ? s.name : ""}>
                  {s.name} ({s.gpus.length} GPU{s.gpus.length > 1 ? "s" : ""}, {s.vram_gib.toFixed(1)} GiB each)
                </option>
              ))}
            </select>
          </label>
          <button disabled={!revision || survey?.state === "running"} onClick={startSurvey}>
            Survey this slot
          </button>
          {survey?.state === "running" &&
            <button onClick={() => api.cancelFit()}>cancel</button>}
        </div>
        <p className="quiet">
          One engine start at the context floor below, measured; everything else is predicted from it.
        </p>
        {progress.length > 0 && <pre className="progress">{progress.join("\n")}</pre>}
        {survey && survey.state !== "running" && survey.state !== "done" && (
          <p className="warn">Survey {survey.state}{survey.error ? `: ${survey.error}` : ""}</p>
        )}
      </section>

      <section className={`card ${survey?.state === "done" ? "" : "inert"}`}>
        <h2>3 · Explore</h2>
        <div className="row">
          <label>At least this context
            <select value={bounds.at_least.context}
                    onChange={(e) => set((b) => { b.at_least.context = Number(e.target.value); return b; })}>
              {contextChoices.map((c) => <option key={c} value={c}>{k(c)}</option>)}
              {!contextChoices.includes(bounds.at_least.context) &&
                <option value={bounds.at_least.context}>{bounds.at_least.context.toLocaleString()}</option>}
            </select>
          </label>
          <label>Sequences at once
            <input type="number" min={1} value={bounds.at_least.sequences}
                   onChange={(e) => set((b) => { b.at_least.sequences = Math.max(1, Number(e.target.value)); return b; })} />
          </label>
          <label>KV reserve (contexts)
            <input type="number" min={1} step={0.5} max={bounds.at_least.sequences}
                   value={bounds.at_least.kv_reserve}
                   onChange={(e) => set((b) => { b.at_least.kv_reserve = Number(e.target.value); return b; })} />
          </label>
          {moe && (
            <label>At most {Math.round(bounds.at_most.slowdown * 100)}% slower than resident
              <input type="range" min={1} max={90} value={Math.round(bounds.at_most.slowdown * 100)}
                     onChange={(e) => set((b) => { b.at_most.slowdown = Number(e.target.value) / 100; return b; })} />
            </label>
          )}
        </div>
        <div className="row">
          <span className="quiet">Never use:</span>
          {KV_DTYPES.map((d) => (
            <label key={d} className="check">
              <input type="checkbox" checked={excluded.includes(d)}
                     onChange={(e) => set((b) => {
                       const now = b.exclude.kv_cache_dtype ?? [];
                       b.exclude.kv_cache_dtype = e.target.checked ? [...now, d] : now.filter((x) => x !== d);
                       return b;
                     })} /> {d}
            </label>
          ))}
        </div>
        <Priorities prefer={bounds.prefer}
                    onChange={(prefer) => set((b) => { b.prefer = prefer; return b; })} />
        {evaluation && (
          <>
            <PointGrid points={evaluation.points} choice={evaluation.choice} />
            {evaluation.choice ? (
              <p className="choice">
                Chosen: <b>{evaluation.choice.kv_cache_dtype}</b> KV at <b>{k(evaluation.choice.context)}</b>
                {evaluation.choice.slowdown != null &&
                  `, ~${Math.round(evaluation.choice.slowdown * 100)}% slower than resident`}
              </p>
            ) : (
              <div className="compromises">
                <p className="warn">Nothing in this slot meets these bounds. It would with:</p>
                {evaluation.compromises.map((c) => (
                  <button key={c.detail} onClick={() => apply(c)}>{c.detail}</button>
                ))}
                {evaluation.compromises.length === 0 && <p className="quiet">no single change found</p>}
              </div>
            )}
          </>
        )}
      </section>

      <section className={`card ${evaluation?.choice ? "" : "inert"}`}>
        <h2>4 · Keep</h2>
        <div className="row">
          <label>Name <input value={name} onChange={(e) => setName(e.target.value)} /></label>
          <label>Handle clients send
            <input value={handle} onChange={(e) => setHandle(e.target.value)} placeholder="e.g. coder" />
          </label>
          <button disabled={!name || !handle} onClick={() => save(false)}>Create intent</button>
          <button disabled={!name || !handle} onClick={() => save(true)}>Create and fit</button>
        </div>
        {saved && <p className="note">Created {saved}. <a href="#/intents">See intents</a></p>}
      </section>
    </div>
  );
}

/** What to maximize above the bounds, in order: each on or off, and moved up or down. */
function Priorities({ prefer, onChange }: { prefer: string[]; onChange: (p: string[]) => void }) {
  const off = PRIORITIES.filter((p) => !prefer.includes(p));
  const move = (i: number, by: number) => {
    const next = [...prefer];
    [next[i], next[i + by]] = [next[i + by], next[i]];
    onChange(next);
  };
  return (
    <div className="row priorities">
      <span className="quiet">Then prefer, in order:</span>
      {prefer.map((p, i) => (
        <span key={p} className="pill">
          {i + 1}. {p.replace("_", " ")}
          <button disabled={i === 0} onClick={() => move(i, -1)} title="higher">↑</button>
          <button disabled={i === prefer.length - 1} onClick={() => move(i, 1)} title="lower">↓</button>
          <button onClick={() => onChange(prefer.filter((x) => x !== p))} title="drop">×</button>
        </span>
      ))}
      {off.map((p) => (
        <button key={p} className="add" onClick={() => onChange([...prefer, p])}>+ {p.replace("_", " ")}</button>
      ))}
    </div>
  );
}
