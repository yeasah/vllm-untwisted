// From what someone wants to an intent a slot can serve (docs/design/intents.md, "Bounds and
// priorities"). One survey -- a single measured start -- predicts everything the slot can do
// with the model; every change to the bounds after that is arithmetic on the manager, so
// the feasible zone and the choice follow the controls as they move. When nothing is
// feasible, the compromises are offered as buttons that make them; a cell of the grid can
// be chosen directly, and becomes bounds that choose it.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api, type BoxSlot, type Bounds, type CatalogueModel, type Compromise, type Evaluation,
  type Box, type Evals, type FactsSummary, type Features, HUB, type HubLoras, type Ladder, type Loras,
  type Point, type Revisions,
  type Select, type Selected, type Survey,
} from "../api/client";
import { useEvents } from "../api/events";
import { Act } from "../components/Act";
import { ModelCard } from "../components/ModelCard";
import { PointGrid } from "../components/PointGrid";
import { formatMetric, type Metric } from "../components/QualityChart";
import { k, KV_DTYPES, kvLabel, PRIORITY_LABELS } from "../names";
import { Modes } from "./Modes";
import { type QuantMode, QuantRule, type Rule } from "./QuantRule";

const PRIORITIES = ["quality", "performance", "kv_precision", "context"] as const;
/** How far under an intent's minimum slot a slot may offer and still count (`fit.NOMINAL_SLACK`). */
const NOMINAL_SLACK = 0.1;
const CONTEXTS = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
const DRAFT = "untwisted.guide";
/** An intent the fit page is to start fitting as it opens: "create and fit". */
export const FIT_NOW = "untwisted.fit-now";
/** An intent being edited is a draft of its own, apart from the guide's: going to the guide
 * is not going back to an edit, and an edit left part way is still there to return to. */
const EDIT_DRAFT = "untwisted.edit";

interface Draft {
  /** How much a slot may shrink -- a share of its budget -- and its fit run, degraded. */
  degraded?: number;
  /** The VRAM a slot must offer in all for the intent to be fitted to it, GiB; 0 any. */
  minSlotGib?: number;
  /** The band a fit holds steady within, as a share of decode (`steady_slowdown`). */
  steadySlowdown?: number;
  model: string;
  quant: string;
  revision: string;
  features: Features;
  offloadGib: number;
  slot: string;
  bounds: Bounds;
  surveyId: string | null;
  handle: string;
  name: string;
  pinned: { point: { kv_cache_dtype: string; context: number; quant?: string | null };
            before: Bounds } | null;
  offloadVision: boolean;
  quantMode: QuantMode;
  minBits: number;
  rule: Rule;
  /** The quant lines a rule keeps to, or null for all of the family's. */
  lines: string[] | null;
  /** The catalogue modes the intent will expose, by id. */
  modes: string[];
  /** The pane on show. */
  pane: string;
  chart: Metric;
  /** What the survey was of: a change to any of it needs another. */
  surveyKey: string | null;
  /** The intent being edited, if this draft is one -- saved over it rather than anew. */
  editing: string | null;
  /** A catalogue speculator, and a draft length other than its own; null for none. */
  speculator?: Speculator | null;
}

interface Speculator { method?: string; model?: string; tokens?: number }

// Tools and reasoning on: they cost nothing, and most harnesses assume both (offered only
// where the model has the parser). Four requests at once: next to nothing on its own, and
// concurrency is half of what an appliance is for, whether or not someone thinks to ask.
// Images too, where the model takes them: with the tower in host RAM and an image held to
// about 1 MP, they cost at most 0.1 GiB of VRAM on every image processor measured (the
// user's sweep, `untwisted image-cost`, 2026-12-20).
const FRESH: Draft = {
  model: "", quant: "", revision: "", features: { tools: true, reasoning: true, vision: true },
  offloadGib: 16, slot: "", surveyId: null, handle: "", name: "", pinned: null, offloadVision: true,
  quantMode: "evals", minBits: 0, chart: "kld", surveyKey: null, lines: null, modes: [], pane: "model", editing: null,
  rule: { family: "", use: "agentic", rank_by: "kld", limits: [] },
  bounds: {
    at_least: { context: 32768, sequences: 4, kv_reserve: 1, loras: 1 },
    at_most: { slowdown: 0.3 }, exclude: {}, prefer: ["quality", "kv_precision"],
  },
};

/** A draft from an intent as it stands, for editing it. */
export function draftOf(intent: {
  id: string; name: string; handle: string; model?: string | null;
  modes?: { id: string }[] | null; requirements?: unknown;
}): Draft {
  const req = (intent.requirements ?? {}) as Record<string, any>;
  const sel = req.select as Record<string, any> | null | undefined;
  return {
    ...FRESH,
    model: intent.model ?? "", name: intent.name, handle: intent.handle, editing: intent.id,
    quant: req.quant ?? "", revision: req.revision ?? "",
    quantMode: sel ? (sel.by === "bits" ? "bits" : "evals") : "exact",
    minBits: sel?.min_bits ?? 0, lines: sel?.quants ?? null,
    rule: { family: sel?.family ?? "", use: sel?.use ?? "agentic", rank_by: sel?.rank_by ?? "kld",
            limits: sel?.limits ?? [] },
    features: { tools: !!req.features?.tools, reasoning: !!req.features?.reasoning,
                vision: !!req.features?.vision },
    offloadGib: req.offload?.gib || FRESH.offloadGib,
    offloadVision: (req.offload?.families ?? []).includes("vision") || !req.features?.vision,
    bounds: {
      at_least: { ...FRESH.bounds.at_least, ...(req.at_least ?? {}) },
      at_most: { ...FRESH.bounds.at_most, ...(req.at_most ?? {}) },
      exclude: req.exclude ?? {}, prefer: req.prefer ?? FRESH.bounds.prefer,
    },
    modes: (intent.modes ?? []).map((m) => m.id),
    degraded: (req as { degraded?: number }).degraded ?? 0,
    minSlotGib: (req as { min_slot_gib?: number }).min_slot_gib ?? 0,
    steadySlowdown: (req as { steady_slowdown?: number }).steady_slowdown ?? 0.02,
    speculator: req.speculator ?? null,
    // On the last pane, where saving is: an edit seldom starts from the model.
    pane: "explore",
  };
}

/** The guide's draft, kept for the browser tab: a reload resumes it, survey and all. */
function loadDraft(key: string): Draft {
  try {
    const raw = sessionStorage.getItem(key);
    return raw ? { ...FRESH, ...JSON.parse(raw) } : FRESH;
  } catch {
    return FRESH;
  }
}

/** The edit page (`#/edit`): the guide, on an intent opened from the Intents page. */
export function EditIntent() {
  return <Guide edit />;
}

export function Guide({ edit = false }: { edit?: boolean }) {
  const key = edit ? EDIT_DRAFT : DRAFT;
  const [draft, setDraft] = useState<Draft>(() => loadDraft(key));
  const update = (change: Partial<Draft>) => setDraft((d) => ({ ...d, ...change }));
  useEffect(() => {
    try {
      sessionStorage.setItem(key, JSON.stringify(draft));
    } catch {
      /* private window: the draft lasts as long as the page */
    }
  }, [draft]);
  const { model, quant, revision, features, offloadGib, slot, bounds, handle, name, pinned,
          quantMode, minBits, rule, lines } = draft;
  const [error, setError] = useState<string | null>(null);

  // -- what ---------------------------------------------------------------------------
  const [catalogue, setCatalogue] = useState<CatalogueModel[]>([]);
  // The model list's search: any part of a name, case ignored ("qw" for every Qwen).
  const [search, setSearch] = useState("");
  const [box, setBox] = useState<Box | null>(null);
  // The practical minimum cards the catalogue names, and the range of them shown: from the
  // lowest to the one nearest what the box has, until moved.
  const rungs = useMemo(() => [...new Set(catalogue.map((m) => m.min_vram).filter((v): v is number => !!v))]
    .sort((a, b) => a - b), [catalogue]);
  const [range, setRange] = useState<[number, number] | null>(null);
  useEffect(() => {
    if (range || !rungs.length || !box) return;
    // The catalogue's figures are cards' nominal GB; the box's, GiB.
    const total = box.gpus.reduce((a, g) => a + g.total_gib, 0) * 2 ** 30 / 1e9;
    const nearest = rungs.reduce((best, v, i) => (Math.abs(v - total) < Math.abs(rungs[best] - total) ? i : best), 0);
    setRange([0, nearest]);
  }, [rungs, box, range]);
  const slots: BoxSlot[] = box?.slots ?? [];
  /** Each catalogue model's own checkpoint, summarized: what it is before any quant. */
  // Each model's own checkpoint, as read: null for one the hub would not describe.
  const [modelFacts, setModelFacts] = useState<Record<string, FactsSummary | null>>({});
  const [revisions, setRevisions] = useState<Revisions | null>(null);
  const [sizes, setSizes] = useState<Record<string, FactsSummary>>({});
  const [facts, setFacts] = useState<FactsSummary | null>(null);

  function loadBox() {
    api.box().then((b) => {
      setBox(b);
      // A slot remembered from before -- another store, one since removed -- is not one to offer.
      const names = b.slots.map((s) => (s.id ? s.name : ""));
      setDraft((d) => ({ ...d, slot: names.includes(d.slot) ? d.slot : names[0] ?? "" }));
    }).catch((e) => setError(e.message));
  }
  useEffect(() => {
    api.catalogue().then(setCatalogue).catch((e) => setError(e.message));
    loadBox();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  // Slots made, changed or removed while the guide is open -- on the Slots page, say.
  useEvents("slots.changed", () => loadBox());

  const entry = catalogue.find((m) => m.name === model);
  const quants = entry?.entries.quant ?? [];

  const loadRevisions = useCallback(() => {
    if (!model || !quant) return;
    api.revisions(model, quant).then((r) => {
      setRevisions(r);
      setDraft((d) => ({
        ...d,
        revision: r.revisions.some((x) => x.revision === d.revision) ? d.revision
          : r.revisions.find((x) => x.cached)?.revision ?? r.revisions[0]?.revision ?? "",
      }));
      // Every revision's size, from header metadata -- downloaded or not -- a couple at a
      // time; the manager keeps what it reads.
      setSizes({});
      const queue = [...r.revisions];
      const next = async (): Promise<void> => {
        const item = queue.shift();
        if (!item) return;
        try {
          const f = await api.facts(r.repo, item.revision);
          setSizes((s) => ({ ...s, [item.revision]: f.summary }));
        } catch {
          /* a revision the hub will not describe: no size shown */
        }
        return next();
      };
      next();
      next();
    }).catch((e) => setError(e.message));
  }, [model, quant]);
  useEffect(() => {
    setRevisions(null);
    loadRevisions();
  }, [loadRevisions]);

  // -- a quant chosen by a rule ---------------------------------------------------------
  // The hub index's LoRAs for the model, browsed below its catalogue modes.
  const [hub, setHub] = useState<HubLoras | null>(null);
  /** The adapter a chosen mode uses, if any: a catalogue mode's LoRA, or the LoRA a browsed
   * one is -- a `hub:` reference, or a mode made from one since the catalogue was read. */
  const loraOf = (id: string) => (id.startsWith(HUB) ? id
    : catalogue.find((m) => m.name === model)?.entries.mode?.find((x) => x.id === id)?.lora
      ?? (hub?.loras.some((l) => l.mode === id) ? id : undefined));
  /** What a chosen mode is called. */
  const modeName = (id: string) =>
    catalogue.find((m) => m.name === model)?.entries.mode?.find((x) => x.id === id)?.name
      ?? hub?.loras.find((l) => l.mode === id || HUB + l.repo === id)?.name ?? id;
  // Fewer adapters chosen than a batch was to mix: it can mix no more than there are.
  const loraCount = Math.max(new Set(draft.modes.map(loraOf).filter(Boolean)).size, 1);
  useEffect(() => {
    setDraft((d) => ((d.bounds.at_least.loras ?? 1) <= loraCount ? d : {
      ...d, bounds: { ...d.bounds, at_least: { ...d.bounds.at_least, loras: loraCount } } }));
  }, [loraCount]);
  const [evals, setEvals] = useState<Evals | null>(null);
  const [ladders, setLadders] = useState<Ladder[]>([]);
  const [loras, setLoras] = useState<Loras | null>(null);
  const [selected, setSelected] = useState<Selected | null>(null);
  useEffect(() => {
    setEvals(null);
    setLadders([]);
    setLoras(null);
    setHub(null);
    setFacts(null);       // the last model's quant: nothing to say of this one
    if (!model) return;
    // Every adapter's rank, read ahead: a mode's cost is known before it is chosen.
    api.loras(model).then(setLoras).catch(() => setLoras(null));
    api.hubLoras(model).then(setHub).catch(() => setHub(null));
    // The family the rule chooses within: EXL3 where there is one -- what this serves best.
    api.quants(model).then((found) => {
      setLadders(found);
      const families = [...new Set(found.map((l) => l.family).filter((f): f is string => !!f))];
      // A draft restored from before may name another model's lines, or a bit-rate floor no
      // revision here has: kept only what still means something.
      const rates = new Set(found.flatMap((l) => l.revisions.map((r) => r.bits)));
      setDraft((d) => {
        const family = families.includes(d.rule.family) ? d.rule.family
          : families.includes("exl3") ? "exl3" : families[0] ?? "";
        const ids = found.filter((l) => l.family === family).map((l) => l.id);
        const lines = d.lines?.filter((id) => ids.includes(id)) ?? null;
        return {
          ...d, lines: lines?.length ? lines : null,
          minBits: d.minBits && !rates.has(d.minBits) ? 0 : d.minBits,
          rule: family === d.rule.family ? d.rule : { ...d.rule, family, limits: [] },
        };
      });
    }).catch((e) => setError(e.message));
    // A rule by evals where there is an eval set, else by bits.
    api.evals(model).then((e) => {
      setEvals(e);
      if (!e.available) setDraft((d) => (d.quantMode === "evals" ? { ...d, quantMode: "bits" } : d));
      // Limits "no worse than" a member this set does not have mean nothing here.
      const labels = new Set((e.checkpoints ?? []).map((m) => m.label));
      setDraft((d) => {
        const limits = d.rule.limits.filter((l) => !l.no_worse_than || labels.has(l.no_worse_than));
        return limits.length === d.rule.limits.length ? d : { ...d, rule: { ...d.rule, limits } };
      });
    }).catch(() => {
      setEvals({ available: false, model, why: "the eval set could not be read" });
      setDraft((d) => (d.quantMode === "evals" ? { ...d, quantMode: "bits" } : d));
    });
  }, [model]);

  const quantFamilies = [...new Set(ladders.map((l) => l.family).filter((f): f is string => !!f))];
  const familyLadders = ladders.filter((l) => l.family === rule.family);
  const bitsOffered = useMemo(() => [...new Set(familyLadders
    .filter((l) => !lines || lines.includes(l.id))
    .flatMap((l) => l.revisions.map((r) => r.bits).filter((b): b is number => b != null)))]
    .sort((a, b) => a - b), [familyLadders, lines]);
  const narrowed = lines ? { quants: lines } : {};
  const select: Select | null = !rule.family ? null
    : quantMode === "bits" ? { by: "bits", family: rule.family, min_bits: minBits, ...narrowed }
    : quantMode === "evals" ? { by: "evals", ...rule, ...narrowed } : null;
  const selectKey = JSON.stringify(select);
  useEffect(() => {
    setSelected(null);
    if (!select || !model) return;
    const t = setTimeout(() => {
      api.selectQuants({ model, select })
        .then(setSelected).catch((e) => setSelected({ choices: [], left: [], why: e.message }));
    }, 150);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectKey, model]);
  const top = selected?.choices[0];

  // What the model is, from the quant chosen -- or with a rule, the best it allows.
  useEffect(() => {
    if (quantMode === "exact") {
      setFacts(revision ? sizes[revision] ?? null : null);
      return;
    }
    const repo = top && entry?.entries.quant.find((q) => q.id === top.quant_id)?.repo;
    if (!top || !repo) return;
    api.facts(repo, top.revision).then((f) => setFacts(f.summary)).catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [quantMode, revision, sizes, top?.quant_id, top?.revision]);

  // A sliding-window model, met with the sequences as they started: one, not four. Each
  // request at once holds its window there, whatever its length; four at a reserve of one
  // left four requests about 9K each (the user, 2026-12-13). Not an edit's, nor a count
  // someone chose.
  // And given back when the model changes to one without: concurrency is still worth having
  // where it is cheap (the user, 2026-12-15) -- unless the one set here was changed since.
  const windowed = !!facts?.request_window_gib;
  const oneForWindows = useRef(false);
  useEffect(() => {
    if (draft.editing) return;
    if (windowed && bounds.at_least.sequences === FRESH.bounds.at_least.sequences
        && bounds.at_least.kv_reserve === 1) {
      oneForWindows.current = true;
      set((b) => { b.at_least.sequences = 1; return b; });
    } else if (!windowed && oneForWindows.current) {
      oneForWindows.current = false;
      if (bounds.at_least.sequences === 1) {
        set((b) => { b.at_least.sequences = FRESH.bounds.at_least.sequences; return b; });
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [windowed]);

  // Every model's own checkpoint, a couple at a time: its parameters (a quant's are packed),
  // its vision tower, its experts -- what the list says of each before one is chosen.
  useEffect(() => {
    const queue = [...catalogue];
    const next = async (): Promise<void> => {
      const m = queue.shift();
      if (!m) return;
      try {
        const f = await api.facts(m.name, "main");
        setModelFacts((all) => ({ ...all, [m.name]: f.summary }));
      } catch {
        // A model the hub will not describe: its list entry says less.
        setModelFacts((all) => ({ ...all, [m.name]: all[m.name] ?? null }));
      }
      return next();
    };
    next();
    next();
  }, [catalogue]);
  // The model chosen, at once: not after the rest of the list.
  useEffect(() => {
    if (!model || model in modelFacts) return;
    api.facts(model, "main").then((f) => setModelFacts((all) => ({ ...all, [model]: f.summary })))
      .catch(() => setModelFacts((all) => ({ ...all, [model]: all[model] ?? null })));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model]);
  const base = modelFacts[model] ?? null;
  // Until the model's own facts are read, what it takes is not known: the pane that offers
  // it waits, rather than offering a guess that changes under the pointer.
  const known = !model || model in modelFacts;
  const params = base?.params ?? null;

  const moe = !!(facts ?? base)?.experts;
  // The adapters the chosen modes use, each once: how many a batch could ever mix.
  const loraIds = [...new Set(draft.modes.map(loraOf).filter((l): l is string => !!l))];
  // Whether it sees images is the model's own: its checkpoint, not whichever quant was
  // last looked at -- which, a moment after choosing another model, is still the old one's.
  const multimodal = ((base ?? facts)?.vision_gib ?? 0) > 0;
  const maxContext = base?.max_position_embeddings ?? facts?.max_position_embeddings ?? 131072;
  const cached = revisions?.revisions.find((r) => r.revision === revision)?.cached ?? false;
  // What a model can do: parsers from the catalogue, a vision tower from the checkpoint.
  const offered = {
    tools: !!entry?.tool_parser, reasoning: !!entry?.reasoning_parser, vision: multimodal,
  };
  const wanted: Features = {
    tools: features.tools && offered.tools, reasoning: features.reasoning && offered.reasoning,
    vision: features.vision && offered.vision,
  };
  // The vision tower first -- the plugin offloads it before experts, from the same budget.
  // A dense model offloads only the tower, which is small: whether, not how much.
  const families = [...(wanted.vision && draft.offloadVision ? ["vision"] : []),
                    ...(moe ? ["experts"] : [])];
  const visionGib = Math.ceil((facts?.vision_gib ?? 0) * 10) / 10 + 0.1;
  // Less, with images, vLLM's processor cache: kept twice, in the API server and the engine.
  const hostCap = box?.memory ? Math.round(((box.memory.limit_gib ?? box.memory.total_gib)
    - (wanted.vision ? PROCESSOR_CACHE_GIB * 2 : 0)) * 10) / 10 : null;
  const offloadTotal = moe ? offloadGib : families.includes("vision") ? visionGib : 0;
  // A speculator the model still lists: one chosen for another model, or since withdrawn, is
  // not asked for.
  const specModels = entry?.spec_models ?? [];
  const specOf = (s: Speculator | null | undefined) => s ? specModels.find((m) =>
    (m.model ?? null) === (s.model ?? null) && (!s.method || m.method === s.method)) ?? null : null;
  const speculator = specOf(draft.speculator) ? draft.speculator ?? null : null;

  /** The intent as drafted. `broad` is what a survey resolves: the rule without its limits,
   * so every evaluation after can apply the limits as they move, without another start.
   * A cell chosen by hand of one quant names that quant exactly. */
  const requirements = (broad = false) => {
    const pinnedQuant = !broad && pinned?.point.quant ? pinned.point.quant : null;
    const exact = quantMode === "exact" || pinnedQuant;
    const at = pinnedQuant ? pinnedQuant.split("@") : null;
    // Broad: the family's every quant, whatever the floor, limits or lines -- each of which
    // an evaluation applies as it stands.
    const { quants: _lines, ...whole } = (select ?? {}) as Select & { quants?: string[] };
    const rule_ = select && broad
      ? (select.by === "bits" ? { ...whole, min_bits: 0 } : { ...whole, limits: [] }) as Select
      : select;
    return {
      quant: at ? at[0] : exact ? quant : top?.quant ?? familyLadders[0]?.name ?? quant,
      revision: at ? at.slice(1).join("@") : exact ? revision : top?.revision ?? revision,
      select: exact ? null : rule_,
      ...bounds,
      features: { ...wanted, max_pixels: null },
      offload: families.length && offloadTotal > 0 ? { gib: offloadTotal, families }
                                                   : { gib: 0, families: [] },
      degraded: draft.degraded ?? 0,
      min_slot_gib: draft.minSlotGib ?? 0,
      steady_slowdown: draft.steadySlowdown ?? 0.02,
      speculator,
    };
  };
  // What the survey measured: the quant choice, and the modes -- whose adapters take VRAM.
  const surveyKey = JSON.stringify([...(quantMode === "exact" ? [model, "exact", quant, revision]
    : [model, quantMode, rule.family]), [...draft.modes].sort(), speculator]);

  // -- download, then survey -----------------------------------------------------------
  const [download, setDownload] = useState<{ bytes: number; total: number | null } | null>(null);
  const downloadKey = useRef<string | null>(null);
  const [survey, setSurvey] = useState<Survey | null>(null);
  const [progress, setProgress] = useState<string[]>([]);
  const surveyId = useRef<string | null>(draft.surveyId);

  useEffect(() => {
    // A survey this tab started before a reload: still the manager's, so pick it up.
    if (draft.surveyId) api.survey(draft.surveyId).then(setSurvey).catch(() => update({ surveyId: null }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Set before anything awaits, so a second click finds the button already disabled.
  const [starting, setStarting] = useState(false);
  const startSurvey = async () => {
    if (starting) return;
    setStarting(true);
    setError(null);
    setProgress([]);
    setEvaluation(null);
    try {
      const started = await api.startSurvey({ model, slot: slot || null, requirements: requirements(true),
                                              modes: draft.modes });
      surveyId.current = started.id;
      update({ surveyId: started.id, surveyKey });
      setSurvey({ id: started.id, state: "running", model, slot: started.slot, error: null, attempts: [] });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setStarting(false);
    }
  };

  const downloadThenSurvey = async () => {
    if (!revisions) return;
    setError(null);
    try {
      const job = await api.download(revisions.repo, revision);
      downloadKey.current = job.key;
      setDownload({ bytes: job.bytes, total: job.total });
    } catch (e) {
      setError((e as Error).message);
    }
  };
  useEvents("download.", ({ type, data }) => {
    if (data.key !== downloadKey.current) return;
    setDownload({ bytes: Number(data.bytes), total: data.total == null ? null : Number(data.total) });
    if (type === "download.done") {
      downloadKey.current = null;
      setDownload(null);
      if (data.state === "done") {
        loadRevisions();
        startSurvey();
      } else {
        setError(`download ${data.state}${data.error ? `: ${data.error}` : ""}`);
      }
    }
  });

  useEvents("fit.attempt", ({ data }) => {
    if (data.intent !== surveyId.current) return;
    const what = (data.quant ? `${data.quant}, ` : "")
      + `${kvLabel(String(data.kv_cache_dtype))} at ${k(Number(data.context ?? bounds.at_least.context))}`;
    setProgress((p) => [...p, data.outcome === "starting" ? `${what}: starting`
      : data.outcome === "downloading" ? `${what}: ${data.detail}`
      : `${what}: ${data.outcome} -- ${data.detail}`]);
  });
  useEvents("survey.planning", ({ data }) => {
    if (data.id !== surveyId.current) return;
    setSurvey((sv) => sv && { ...sv, planning: String(data.detail) });
  });
  useEvents("survey.done", ({ data }) => {
    if (data.id !== surveyId.current) return;
    api.survey(String(data.id)).then(setSurvey).catch((e) => setError(e.message));
    // What it measured of the box -- the link, the cache's disk -- said now.
    api.box().then(setBox).catch(() => {});
  });

  // -- evaluation, on every change once there is a survey ------------------------------
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const ruled = !!survey?.quants?.length;
  const pinnedQuant = pinned?.point.quant ?? null;
  useEffect(() => {
    if (!survey || survey.state !== "done") return;
    const t = setTimeout(() => {
      api.evaluate(survey.id, { ...bounds, ...(ruled ? { select, quants: pinnedQuant ? [pinnedQuant] : null } : {}) })
        .then(setEvaluation).catch((e) => setError(e.message));
    }, 120);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bounds, survey, selectKey, pinnedQuant]);
  const surveyStale = !!survey && !!draft.surveyKey && draft.surveyKey !== surveyKey;
  const [shownQuant, setShownQuant] = useState<string | null>(null);
  // The quant whose grid is shown: the one asked for while the rule still allows it, else
  // the one chosen, else the best.
  const gridQuant = evaluation?.points.some((p) => p.quant === shownQuant) ? shownQuant
    : evaluation?.choice?.quant ?? evaluation?.points.find((p) => p.quant)?.quant ?? null;

  const set = (change: (b: Bounds) => Bounds) => {
    setNote(null);
    setDraft((d) => {
      const next = change(structuredClone(d.bounds));
      next.at_least.kv_reserve = Math.min(Math.max(next.at_least.kv_reserve, 1), next.at_least.sequences);
      next.at_least.loras = Math.min(Math.max(next.at_least.loras ?? 1, 1), next.at_least.sequences,
                                     Math.max(loraIds.length, 1));
      return { ...d, bounds: next };
    });
  };

  const apply = (c: Compromise) => c.bound === "offload" ? update({ offloadGib: Number(c.to) }) : set((b) => {
    if (c.bound === "slowdown") b.at_most.slowdown = Number(c.to);
    if (c.bound === "context") b.at_least.context = Number(c.to);
    if (c.bound === "kv_reserve") b.at_least.kv_reserve = Number(c.to);
    if (c.bound === "exclude") {
      b.exclude.kv_cache_dtype = (b.exclude.kv_cache_dtype ?? []).filter((d) => d !== c.with);
    }
    return b;
  });

  /** Choose a cell directly: bounds that choose exactly it -- its context as the floor,
   * every other KV type ruled out -- remembering the bounds before, to go back to. */
  const pick = (p: Point) => {
    const blocking = p.why && p.why !== "excluded" && !p.why.startsWith("below the");
    if (blocking) {
      setNote(`${p.quant ? `${p.quant}, ` : ""}${kvLabel(p.kv_cache_dtype)} at ${k(p.context)} cannot be chosen: ${p.why}`);
      return;
    }
    setNote(null);
    setDraft((d) => ({
      ...d,
      pinned: { point: { kv_cache_dtype: p.kv_cache_dtype, context: p.context, quant: p.quant ?? null },
                before: d.pinned?.before ?? d.bounds },
      bounds: {
        ...structuredClone(d.bounds),
        at_least: { ...d.bounds.at_least, context: p.context },
        exclude: { ...d.bounds.exclude,
                   kv_cache_dtype: KV_DTYPES.filter((x) => x !== p.kv_cache_dtype) },
      },
    }));
  };
  const unpin = () => setDraft((d) => (d.pinned ? { ...d, bounds: d.pinned.before, pinned: null } : d));

  // -- keeping it as an intent -----------------------------------------------------------
  const [saved, setSaved] = useState<{ handle: string; edited: boolean } | null>(null);
  const [keepError, setKeepError] = useState<string | null>(null);
  const handleProblem = handleIssue(handle);
  /** Create the intent -- or, editing, save over it -- and start the guide afresh: what was
   * kept is on the Intents page, and editing it again is how to come back to it. With a fit,
   * on to the fit's own page. */
  const save = async (andFit: boolean) => {
    setKeepError(null);
    try {
      const body = { name: name.trim() || handle, requirements: requirements(),
                     modes: draft.modes.map((mode) => ({ mode })) };
      const intent = draft.editing
        ? await api.patchIntent(draft.editing, { ...body, handle, model })
        : await api.createIntent({ ...body, handle, model });
      setSaved({ handle: intent.handle, edited: !!draft.editing });
      reset();
      if (andFit) {
        // To the fit's own page, which starts it -- every slot, as a fit from there does --
        // and says there how it goes, or why it could not.
        try { sessionStorage.setItem(FIT_NOW, intent.id); } catch { /* the page offers Fit */ }
        window.location.hash = `#/fit/${encodeURIComponent(intent.id)}`;
      } else {
        window.location.hash = "#/models";      // made or saved: back where it began
      }
    } catch (e) {
      setKeepError((e as Error).message);
    }
  };

  // An intent opened from the Intents page: every choice as it stands, to change any of it.
  useEffect(() => {
    if (!edit) return;
    const open = (e: Event) => {
      const intent = (e as CustomEvent).detail;
      setDraft({ ...draftOf(intent), slot });
      setSurvey(null);
      setEvaluation(null);
      setProgress([]);
      setSaved(null);
      surveyId.current = null;
    };
    window.addEventListener("untwisted:edit-intent", open);
    return () => window.removeEventListener("untwisted:edit-intent", open);
  });

  const contextChoices = useMemo(
    () => CONTEXTS.filter((c) => c <= maxContext).concat(CONTEXTS.includes(maxContext) ? [] : [maxContext]),
    [maxContext]);
  const excluded = bounds.exclude.kv_cache_dtype ?? [];
  const running = survey?.state === "running" || download !== null || starting;
  // Asked for, and not yet heard from: a survey before its first line, a download before
  // its first bytes -- the button says it is under way rather than looking idle.
  const waiting = starting || (survey?.state === "running" && progress.length === 0)
    || (download !== null && download.bytes === 0);
  const changeMode = (m: QuantMode) => setDraft((d) => ({
    ...d, quantMode: m, pinned: null,
    bounds: { ...d.bounds, prefer: m === "exact" ? d.bounds.prefer.filter((p) => p !== "quality")
      : d.bounds.prefer.includes("quality") ? d.bounds.prefer : ["quality", ...d.bounds.prefer] },
  }));
  const rankedBy = quantMode === "bits" ? "bits" : rule.rank_by;
  const reset = () => {
    setDraft({ ...FRESH, slot });
    setSurvey(null);
    setEvaluation(null);
    setProgress([]);
    surveyId.current = null;
  };

  // -- the panes -------------------------------------------------------------------------
  const modes = entry?.entries.mode ?? [];
  const PANES = [
    { id: "model", title: "Model" },
    { id: "use", title: "Use" },
    ...(modes.length || hub?.loras.length ? [{ id: "modes", title: "Modes" }] : []),
    { id: "quality", title: "Quality" },
    { id: "concurrency", title: "Concurrency" },
    { id: "performance", title: "Performance" },
    { id: "advanced", title: "Advanced" },
    { id: "explore", title: "Priorities" },
  ];
  const at = Math.max(PANES.findIndex((p) => p.id === draft.pane), 0);
  const go = (id: string) => update({ pane: id });
  // Where each bound a compromise would change is set.
  const paneOf: Record<string, string> = {
    context: "use", kv_reserve: "concurrency", slowdown: "performance", exclude: "advanced",
    offload: "performance",
  };
  const pane = (id: string, body: React.ReactNode) => (
    <section key={id} className="card pane" hidden={PANES[at].id !== id} aria-label={id}>
      {body}
      <div className="row panenav">
        {at > 0 && <button onClick={() => go(PANES[at - 1].id)}>← {PANES[at - 1].title}</button>}
        {at < PANES.length - 1 && (
          <button className="next" disabled={!model} onClick={() => go(PANES[at + 1].id)}>
            {PANES[at + 1].title} →</button>
        )}
      </div>
    </section>
  );
  const slotNow = slots.find((x) => (x.id ? x.name : "") === slot);

  if (edit && !draft.editing) {
    return (
      <p className="quiet">
        Nothing is being edited: choose <b>edit</b> on a model, on the <a href="#/models">Models</a> page.
        {saved && ` ${saved.edited ? "Saved" : "Created"} ${saved.handle}.`}
      </p>
    );
  }
  return (
    <div className="guide">
      {error && <p className="error">{error}</p>}
      {saved && (
        <p className="note">{saved.edited ? "Saved" : "Created"} {saved.handle}. <a href="#/models">See models</a>
          <button className="add" onClick={() => setSaved(null)}>×</button></p>
      )}
      <div className="cardhead">
        <h2>{draft.editing ? `Editing ${draft.name || draft.handle}` : "New model"}</h2>
        <a className="quietlink" href="#/models">← models</a>
      </div>
      {draft.editing && <p className="note">Saving changes it in place.</p>}
      <nav className="tabs panetabs">
        {PANES.map((p, i) => (
          <button key={p.id} className={i === at ? "on" : ""} disabled={!model && p.id !== "model"}
                  onClick={() => go(p.id)}>{i + 1} · {p.title}</button>
        ))}
        <button className="add" onClick={reset} title="start again">start again</button>
      </nav>

      {pane("model", <>
        <h2>The model</h2>
        <p className="quiet">What to serve. Each is a base model; how it is quantized comes later, under Quality.</p>
        <div className="modelpane">
          <div className="modelsearch">
            <input type="search" placeholder="search models" value={search} aria-label="search models"
                   onChange={(e) => setSearch(e.target.value)} />
            {rungs.length > 1 && range && <RungRange rungs={rungs} range={range} onChange={setRange} />}
          <ul className="modellist">
            {grouped(catalogue.filter((m) => m.name.toLowerCase().includes(search.trim().toLowerCase())
                       && (!m.min_vram || !range || (m.min_vram >= rungs[range[0]] && m.min_vram <= rungs[range[1]]))))
              .map(([rung, models]) => [
                <li key={`rung-${rung ?? "other"}`} className="rung"
                    style={{ borderColor: rungColour(rungs, rung) }}>
                  {rung ? `${rung} GB and up` : "other"}
                </li>,
                ...models.map((m) => {
              const f = modelFacts[m.name];
              return (
                <li key={m.id}>
                  <button className={m.name === model ? "on" : ""} onClick={() => {
                    if (m.name === model) return;
                    // Everything chosen of another model's quants, modes and evals goes: none
                    // of it means anything here. What it is for starts where its publisher
                    // positions it -- where the KLD mix starts.
                    setDraft((d) => ({
                      ...d, model: m.name, quant: "", revision: "", modes: [], lines: null,
                      // The model's part of its name, as clients often want it -- or the
                      // start of what they do. Not over one typed, nor an intent's own.
                      handle: !d.editing && (!d.handle || d.handle === suggestedHandle(d.model))
                        ? suggestedHandle(m.name) : d.handle,
                      minBits: 0, pinned: null, quantMode: "evals", chart: "kld",
                      rule: { family: "", use: m.use === "agentic" ? "agentic" : "chat", rank_by: "kld", limits: [] },
                      bounds: { ...d.bounds, prefer: d.bounds.prefer.includes("quality") ? d.bounds.prefer
                                                     : ["quality", ...d.bounds.prefer] },
                    }));
                    setSurvey(null);
                    setEvaluation(null);
                    setProgress([]);
                  }}>
                    <b>{m.name.split("/")[1] ?? m.name}</b>
                    <span className="quiet"> {m.name.split("/")[0]}</span>
                    <span className="badges">
                      {f?.params && <i>{billions(f.params.total)}{f.experts ? ` · ${billions(f.params.active)} active` : ""}</i>}
                      {(f?.vision_gib ?? 0) > 0 && <i>images</i>}
                      {m.tool_parser && <i>tools</i>}
                      {m.reasoning_parser && <i>reasoning</i>}
                      {m.use === "agentic" && <i>agentic</i>}
                      <i title="a practical minimum card">{m.min_vram ? `${m.min_vram} GB+` : "any card"}</i>
                    </span>
                  </button>
                </li>
              );
            })])}
          </ul>
          </div>
          <div className="modeldetail">
            {!entry && <p className="quiet">Choose a model on the left.</p>}
            {entry && <>
              <h3>{entry.name}</h3>
              <p>
                {params ? `${billions(params.total)} parameters` + (params.active < params.total * 0.9
                  ? `, ${billions(params.active)} active a token` : "") + ". " : ""}
                Text{multimodal ? " and images" : ""}
                {offered.tools ? "; calls tools" : ""}{offered.reasoning ? "; reasons before answering" : ""}.
                {" "}{entry.min_vram ? `Practical on a ${entry.min_vram} GB card or larger.`
                  : "Small enough for any card that runs the appliance."}
                {entry.use === "agentic" ? " Positioned for agent work." : ""}
              </p>
              <ModelCard repo={entry.name} />
            </>}
          </div>
        </div>
      </>)}

      {pane("use", <>
        <h2>What it is for</h2>
        <p className="quiet">
          What you know first about how it will be used. These shape what quality means and how
          much memory each session takes.
        </p>
        {!known ? <p className="quiet"><span className="spinner" aria-hidden />reading {model}…</p> : <>
        <div className="row">
          <label>Used for
            <select value={rule.use} onChange={(e) => update({ rule: { ...rule, use: e.target.value as Rule["use"] } })}>
              <option value="agentic">agent work (tools, code)</option>
              <option value="chat">conversation</option>
            </select>
            <span className="hint">weighs quality by the kind of text it will see</span>
          </label>
          <label>At least this context
            <select value={bounds.at_least.context}
                    onChange={(e) => set((b) => { b.at_least.context = Number(e.target.value); return b; })}>
              {contextChoices.map((c) => <option key={c} value={c}>{k(c)}</option>)}
              {!contextChoices.includes(bounds.at_least.context) &&
                <option value={bounds.at_least.context}>{k(bounds.at_least.context)}</option>}
            </select>
            <span className="hint">the longest session, prompt and answer together</span>
          </label>
        </div>
        {(offered.tools || offered.reasoning || offered.vision) && (
          <div className="row">
            <span className="quiet">It should:</span>
            {(["tools", "reasoning", "vision"] as const).filter((f) => offered[f]).map((f) => (
              <label key={f} className="check" title={FEATURE_HINTS[f]}>
                <input type="checkbox" checked={features[f]}
                       onChange={(e) => update({ features: { ...features, [f]: e.target.checked } })} /> {FEATURE_LABELS[f]}
              </label>
            ))}
          </div>
        )}
        {specModels.length > 0 && (
          <div className="row">
            <label title={SPECULATOR_HINT}>Speculative decoding
              <select value={speculator ? specModels.indexOf(specOf(speculator)!) : -1}
                      onChange={(e) => {
                        const m = specModels[Number(e.target.value)];
                        update({ speculator: m ? { method: m.method, model: m.model } : null });
                      }}>
                <option value={-1}>none</option>
                {specModels.map((m, i) => <option key={i} value={i}>{specLabel(m)}</option>)}
              </select>
              <span className="hint">{SPECULATOR_HINT}</span>
            </label>
            {speculator && (
              <label>Draft tokens
                <input type="number" min={1} max={32}
                       placeholder={String(specOf(speculator)?.num_speculative_tokens ?? "")}
                       value={speculator.tokens ?? ""}
                       onChange={(e) => update({ speculator: { ...speculator,
                         tokens: e.target.value ? Number(e.target.value) : undefined } })} />
                <span className="hint">empty: the catalogue's</span>
              </label>
            )}
          </div>
        )}
        </>}
      </>)}

      {(modes.length > 0 || !!hub?.loras.length) && pane("modes", <>
        <h2>Modes</h2>
        <Modes modes={modes} entries={entry?.entries ?? {}} loras={loras} hub={hub} chosen={draft.modes}
               onChange={(m) => update({ modes: m })} batch={bounds.at_least.loras ?? 1} moe={moe}
               model={model} onHubChange={() => api.hubLoras(model).then(setHub).catch(() => {})}
               family={quantMode === "exact" ? ladders.find((l) => l.name === quant)?.family ?? "" : rule.family} />
      </>)}

      {pane("quality", <>
        <h2>Quality</h2>
        <p className="quiet">
          How it is quantized: smaller weights leave more room, and lose some of what the full model knows.
        </p>
        {model && (
          <QuantRule mode={quantMode} onMode={changeMode} families={quantFamilies} ladders={familyLadders}
                     lines={lines} onLines={(l) => update({ lines: l })} minBits={minBits}
                     onMinBits={(b) => update({ minBits: b })} bits={bitsOffered}
                     rule={rule} onRule={(r) => update({ rule: r })} chart={draft.chart}
                     onChart={(c) => update({ chart: c })} evals={evals} selected={selected}
                     exact={<div className="row">
          <label>Quant
            <select value={quant} onChange={(e) => update({ quant: e.target.value, revision: "" })} disabled={!model}>
              <option value="">choose…</option>
              {quants.map((q) => <option key={q.id}>{q.name}</option>)}
            </select>
          </label>
          <label>Revision
            <select value={revision} onChange={(e) => update({ revision: e.target.value })} disabled={!revisions}>
              {revisions?.revisions.map((r) => (
                <option key={r.revision} value={r.revision}>
                  {r.revision}
                  {/* Both: what it takes of the card, and what it is to download -- one alone, on
                      the GPU, read as the whole of a quant some 3 GiB larger (the user, 2026-12-12). */}
                  {sizes[r.revision] ? ` · ${sizes[r.revision].vram_gib ?? sizes[r.revision].weights_gib} GiB on the GPU`
                    + (sizes[r.revision].vram_gib != null && sizes[r.revision].weights_gib !== sizes[r.revision].vram_gib
                      ? `, ${sizes[r.revision].weights_gib} GiB of files` : "") : ""}
                  {r.cached ? "" : " · not downloaded"}
                </option>
              ))}
            </select>
          </label>
        </div>} />
        )}
        {facts && (
          <p className="quiet">
            {quantMode === "exact" ? "This quant: " : "The best it allows: "}
            <span title="what the card holds of it: the token embedding in host RAM, the vision tower only with vision">
              {facts.vram_gib ?? facts.weights_gib} GiB of weights on the GPU</span>
            {facts.vram_gib != null && facts.weights_gib !== facts.vram_gib && ` (${facts.weights_gib} GiB of files to download)`}
            {facts.embedding_on_host && facts.embedding_gib
              ? ` · token embedding (${facts.embedding_gib} GiB stored) kept in host RAM` : ""}
            {facts.engram_gib ? ` · ${facts.engram_gib} GiB engram table, read from disk as it runs` : ""}
            {multimodal ? ` · vision tower ${facts.vision_gib} GiB, when wanted` : ""}
            {facts.max_position_embeddings ? ` · up to ${k(facts.max_position_embeddings)} context` : ""}
            <span title="the checkpoint's architecture"> · {facts.architecture}</span>
          </p>
        )}
      </>)}

      {pane("concurrency", <>
        <h2>Concurrency</h2>
        <p className="quiet">
          How many requests it serves at once. Past each of these, requests wait their turn: the
          first token comes later, though nothing fails.
        </p>
        <div className="row">
          <label>Most requests at once
            <NumberField value={bounds.at_least.sequences} min={1}
                         onChange={(v) => set((b) => { b.at_least.sequences = v; return b; })} />
            <span className="hint">
              {facts?.request_window_gib
                ? `not free on this model: its sliding-window layers hold a window for each request at once, `
                  + `about ${facts.request_window_gib.fp8} GiB in 8-bit KV (${facts.request_window_gib.auto} in 16-bit) `
                  + `whatever its length -- besides the tokens the reserve below holds. A fit provides that, or says it cannot`
                : `several at once cost little on their own -- they share the model -- and an agent harness
              often runs a few in parallel`}
            </span>
          </label>
          <label>Of those, at full context together
            <NumberField value={bounds.at_least.kv_reserve} min={1} max={bounds.at_least.sequences} step={0.5}
                         disabled={bounds.at_least.sequences === 1}
                         onChange={(v) => set((b) => { b.at_least.kv_reserve = v; return b; })} />
            <span className="hint">
              {bounds.at_least.sequences === 1
                ? "one sequence: one session at full length"
                : `room in the KV cache for this many full-length sessions; the rest share what is left (1 to ${bounds.at_least.sequences}). Each one more costs a whole context of KV.`}
            </span>
          </label>
          {loraIds.length > 1 && (
            <label>LoRAs in one batch
              <NumberField value={bounds.at_least.loras ?? 1} min={1}
                           max={Math.min(bounds.at_least.sequences, loraIds.length)}
                           onChange={(v) => set((b) => { b.at_least.loras = v; return b; })} />
              <span className="hint">
                requests for different adapters ({draft.modes.filter(loraOf).map(modeName).join(", ")}) share
                a batch up to this many;
                past it they wait their turn. Each costs its own LoRA buffers.
              </span>
            </label>
          )}
        </div>
      </>)}

      {pane("performance", <>
        <h2>Performance</h2>
        {!moe ? (
          <p className="quiet">
            Nothing to set for {model || "this model"}: a dense model's weights all stay in VRAM, so it
            decodes as fast as the card does.
          </p>
        ) : <>
          <p className="quiet">
            A mixture of experts reads only a few experts a token, so those it uses least can live in
            host RAM -- and decoding slows when it needs one that is not in VRAM.
          </p>
          <div className="row">
            <label>Host RAM for offloaded weights (GiB)
              <NumberField value={offloadGib} min={0} max={hostCap ?? undefined}
                           onChange={(v) => update({ offloadGib: v })} />
              <span className="hint">
                {families.includes("vision") ? "the vision tower first, then " : ""}
                experts the VRAM slots do not hold; a fit gives back what goes unused.
                {box?.memory && ` At most ${hostCap} GiB: this box has ${box.memory.total_gib} GiB,
                  ${box.memory.available_gib} free now -- shared with everything else on it.`}
              </span>
            </label>
            <label>At most {Math.round(bounds.at_most.slowdown * 100)}% slower than resident
              <input type="range" min={1} max={90} value={Math.round(bounds.at_most.slowdown * 100)}
                     onChange={(e) => set((b) => { b.at_most.slowdown = Number(e.target.value) / 100; return b; })} />
              <span className="hint">than if every expert were in VRAM: the price of fitting a larger model</span>
            </label>
          </div>
        </>}
      </>)}

      {pane("advanced", <>
        <h2>Advanced</h2>
        <p className="quiet">Choices with good defaults, for when they matter.</p>
        <div className="row">
          <label>Run degraded if a slot shrinks by up to (%)
            <input type="number" min={0} max={50} value={Math.round((draft.degraded ?? 0) * 100)}
                   onChange={(e) => {
                     const v = Number(e.target.value);
                     if (Number.isFinite(v) && v >= 0 && v <= 50) update({ degraded: v / 100 });
                   }} />
            <span className="hint">
              0: any shrink makes its fit stale, to refit. Within this, the fit still runs -- an offloaded MoE
              with fewer experts resident, anything else at the context that still fits -- and says so.
            </span>
          </label>
          <label>Hold steady within (points of slowdown)
            <input type="number" min={0} max={25} step={0.5} value={Math.round((draft.steadySlowdown ?? 0.02) * 1000) / 10}
                   onChange={(e) => {
                     const v = Number(e.target.value);
                     if (Number.isFinite(v) && v >= 0 && v <= 25) update({ steadySlowdown: v / 100 });
                   }} />
            <span className="hint">
              How near the slowdown allowed a fit holds what it has: a start over by at most this is kept rather
              than download another quant or leave the last fit's choice, and a prediction must be this far under
              to move a refit. 0 does exactly what the bounds say; more spares downloads and storage for a little speed.
            </span>
          </label>
          <label>Only slots offering at least (GiB)
            <input type="number" min={0} step={0.5} value={draft.minSlotGib ?? 0}
                   onChange={(e) => {
                     const v = Number(e.target.value);
                     if (Number.isFinite(v) && v >= 0) update({ minSlotGib: v });
                   }} />
            <span className="hint">
              0: every slot. Slots offering less -- on every card they span, or one card's share for
              "any one of" -- are not fitted, and a fit made there before is set aside with its download.
              For slots it is known not to fit, or whose compromises are of no interest. Nominal: a slot
              within 10% under it still counts -- "16" takes a 15.5 GiB card.
            </span>
          </label>
          {(draft.minSlotGib ?? 0) > 0 && (
            <p className="quiet">
              Of the slots here: {slots.filter((x) => x.id).map((x) => {
                const offers = x.vram_gib * (x.any_of ? 1 : Math.max(x.gpus.length, 1));
                const ok = offers + 1e-6 >= (draft.minSlotGib ?? 0) * (1 - NOMINAL_SLACK);
                return `${x.name} (${offers.toFixed(1)} GiB) ${ok ? "fitted" : "left out"}`;
              }).join(" · ")}
            </p>
          )}
        </div>
        <div className="row">
          <span className="quiet">Never use KV:</span>
          {KV_DTYPES.map((d) => (
            <label key={d} className="check" title={d}>
              <input type="checkbox" checked={excluded.includes(d)}
                     onChange={(e) => set((b) => {
                       const now = b.exclude.kv_cache_dtype ?? [];
                       b.exclude.kv_cache_dtype = e.target.checked ? [...now, d] : now.filter((x) => x !== d);
                       return b;
                     })} /> {kvLabel(d)}
            </label>
          ))}
        </div>
        {wanted.vision && (
          <label className="check">
            <input type="checkbox" checked={draft.offloadVision}
                   onChange={(e) => update({ offloadVision: e.target.checked })} />
            {moe ? "the vision tower in host RAM too" : "keep the vision tower in host RAM"}
            {(facts ?? base)?.vision_gib ? ` (${(facts ?? base)!.vision_gib} GiB)` : ""}
          </label>
        )}
      </>)}

      {pane("explore", <>
        <h2>Priorities</h2>
        {/* The intent's own, and kept with it: settled here with or without a survey, which
            only shows what each order would choose. */}
        <h3 className="section">What matters most</h3>
        <Priorities prefer={bounds.prefer}
                    offered={PRIORITIES.filter((p) => p !== "quality" || quantMode !== "exact")}
                    onChange={(prefer) => set((b) => { b.prefer = prefer; return b; })} />
        {!draft.editing && (
          <p className="quiet">
            Sure it will work in a slot?{" "}
            <Act disabled={!handle || !!handleProblem}
                 title={handle ? undefined : "give it a handle, below, first"}
                 run={() => save(true)}>
              Create it and go straight to fitting</Act>
            {!handle && <span> (give it a handle below first)</span>}
          </p>
        )}
        <h3 className="section">Explore</h3>
        <p className="quiet">
          What all of the above can be in a slot. One engine start, measured, and every other setting
          predicted from it, so you can see whether it is achievable, what it would get, and,
          if it is not, what it would have to give up and where. A fit does the same with more starts,
          and keeps what holds.
        </p>
        <div className="row">
          <label>Slot
            <select value={slot} onChange={(e) => update({ slot: e.target.value })}>
              {slots.map((s) => (
                <option key={s.name} value={s.id ? s.name : ""}>
                  {s.name} ({s.any_of && s.gpus.length > 1 ? `any one of ${s.gpus.length} GPUs, ${s.vram_gib.toFixed(1)} GiB`
                    : `${s.gpus.length} GPU${s.gpus.length > 1 ? "s" : ""}, ${s.vram_gib.toFixed(1)} GiB each`})
                </option>
              ))}
            </select>
          </label>
          {quantMode === "exact" ? (
            <Act disabled={!revision || running} busy={waiting} run={cached ? startSurvey : downloadThenSurvey}>
              {cached ? "Survey this slot" : "Download and survey"}
            </Act>
          ) : (
            <Act disabled={!selected?.choices.length || running} busy={waiting} run={startSurvey}
                 title="one start, of a downloaded quant if the rule allows one; every other quant predicted from it">
              Survey this slot
            </Act>
          )}
          {survey?.state === "running" && <Act run={() => api.cancelFit()}>cancel</Act>}
        </div>
        {box && <BoxLine box={box} slot={slotNow} />}
        {(() => {
          // Nominal card sizes: a "16 GB" card reports 15.9 GiB, and a slot keeps a little back.
          const has = slotNow ? slotNow.vram_gib * (slotNow.any_of ? 1 : slotNow.gpus.length) : null;
          // Loosely: the figure already allows for a card shared with a desktop, and a
          // 12 GB card shared so has a 10.5 GiB slot at most (as the user put it, 2026-12-05).
          return entry?.min_vram && has !== null && has < entry.min_vram * VRAM_WARN_SHARE ? (
            <p className="warn">
              {slotNow!.name} has {has.toFixed(1)} GiB; {model} is practical on {entry.min_vram} GB or more.
              A survey will say what fits, but expect little.
            </p>
          ) : null;
        })()}
        <p className="quiet">
          One engine start, measured; everything else -- every quant, KV type and context -- is predicted
          from it, and every change below is judged again without another.
        </p>
        {download && (
          <div className="row">
            <div className="bar"><div style={{ width: `${download.total ? 100 * download.bytes / download.total : 0}%` }} /></div>
            <span className="quiet">
              downloading {(download.bytes / 2 ** 30).toFixed(1)}
              {download.total ? ` of ${(download.total / 2 ** 30).toFixed(1)}` : ""} GiB
            </span>
          </div>
        )}
        {survey?.state === "running" && progress.length === 0 && (
          <p className="quiet">{survey.planning ? `${survey.planning}…` : "starting…"}</p>
        )}
        {progress.length > 0 && <pre className="progress">{progress.join("\n")}</pre>}
        {surveyStale && (
          <p className="warn">The survey was of another quant choice or other modes; survey again for these.</p>
        )}
        {survey && survey.state !== "running" && survey.state !== "done" && (
          <p className="warn">Survey {survey.state}{survey.error ? `: ${survey.error}` : ""}</p>
        )}
        <div className={survey?.state === "done" ? "" : "inert"}>
          {pinned && (
            <p className="pinned note">
              Chosen by hand: {pinned.point.quant ? `${pinned.point.quant}, ` : ""}
              {kvLabel(pinned.point.kv_cache_dtype)} at {k(pinned.point.context)} --
              the other KV types are ruled out and the context floor set to it
              {pinned.point.quant ? "; it will name that quant exactly" : ""}.
              <button onClick={unpin}>unpin</button>
            </p>
          )}
          {evaluation?.why && <p className="warn">{evaluation.why}</p>}
          {evaluation && (
            <>
              {ruled && (
                <QuantTable points={evaluation.points} choice={evaluation.choice} metric={rankedBy}
                            shown={gridQuant} onShow={setShownQuant}
                            cached={new Set((survey?.quants ?? []).filter((c) => c.cached)
                                                                    .map((c) => `${c.quant}@${c.revision}`))} />
              )}
              <PointGrid points={ruled ? evaluation.points.filter((p) => p.context > 0 && p.quant === gridQuant)
                           : evaluation.points}
                         choice={evaluation.choice} onPick={pick} />
              {note && <p className="warn">{note}</p>}
              {evaluation.choice ? (
                <p className="choice">
                  Chosen: {evaluation.choice.quant && <><b>{evaluation.choice.quant}</b> with </>}
                  <b>{kvLabel(evaluation.choice.kv_cache_dtype)}</b> KV at <b>{k(evaluation.choice.context)}</b>
                  {evaluation.choice.slowdown != null &&
                    `, ~${Math.round(evaluation.choice.slowdown * 100)}% slower than resident`}
                  <span className="quiet"> -- or choose another cell</span>
                </p>
              ) : (
                <div className="compromises">
                  <p className="warn">Nothing in this slot meets these bounds. It would with:</p>
                  {evaluation.compromises.map((c) => (
                    <span key={c.detail} className="compromise">
                      {/* More host RAM than the box has is no remedy to offer as one. */}
                      <button onClick={() => apply(c)}
                              disabled={c.bound === "offload" && hostCap != null && Number(c.to) > hostCap}
                              title={c.bound === "offload" && hostCap != null && Number(c.to) > hostCap
                                ? `more than the ${hostCap} GiB of host RAM there is` : undefined}>{c.detail}</button>
                      {paneOf[c.bound] && (
                        <button className="add" onClick={() => go(paneOf[c.bound])}>
                          see {PANES.find((p) => p.id === paneOf[c.bound])?.title}</button>
                      )}
                    </span>
                  ))}
                  {evaluation.compromises.length === 0 && <p className="quiet">no single change found</p>}
                </div>
              )}
            </>
          )}
        </div>
        {/* Never waiting on a survey: one need not be run -- the way straight to fitting
            above wants a handle -- and editing, one change need not cost a start. */}
        <div className="keep">
          <h3>{draft.editing ? `Save over ${draft.name || draft.handle}` : "Keep it"}</h3>
          {/* What is being named: chosen panes ago, and not otherwise on this one. */}
          <p className="keeping">
            <b>{model}</b>
            {" · "}{quantMode === "exact" ? `${quant}@${revision}`
              : quantMode === "bits" ? `quant by bit rate${rule.family ? ` (${rule.family})` : ""}`
              : `quant by evals${rule.family ? ` (${rule.family})` : ""}`}
            {` · at least ${k(bounds.at_least.context)} context`}
            {draft.modes.length ? ` · modes ${draft.modes.map(modeName).join(", ")}` : ""}
          </p>
          {!draft.editing && !evaluation?.choice && (
            <p className="quiet">Not surveyed: kept as chosen above, for a fit to find what holds.</p>
          )}
          <div className="row">
            <label>Handle clients send
              <input value={handle} onChange={(e) => update({ handle: e.target.value })} placeholder="e.g. coder" />
              {handle && handleProblem && <span className="hint warn">{handleProblem}</span>}
            </label>
            <label>Name (optional)
              <input value={name} onChange={(e) => update({ name: e.target.value })} placeholder={handle || "the handle"} />
            </label>
            <Act disabled={!handle || !!handleProblem} run={() => save(false)}>
              {draft.editing ? "Save changes" : "Create it"}</Act>
            <Act disabled={!handle || !!handleProblem} run={() => save(true)}>
              {draft.editing ? "Save and refit" : "Create and fit"}</Act>
            {draft.editing && (
              <button className="add" onClick={() => { reset(); window.location.hash = "#/models"; }}>
                stop editing</button>
            )}
          </div>
          {keepError && <p className="error">{keepError}</p>}
        </div>
      </>)}
    </div>
  );
}

/** Below this share of a model's practical card (nominal GB, against a slot's GiB), the
 * survey warns that it will do little. */
const VRAM_WARN_SHARE = 0.8;

/** Models by their practical card, largest first; those without one last, as "other". */
function grouped<T extends { min_vram?: number }>(models: T[]): [number | null, T[]][] {
  const by = new Map<number | null, T[]>();
  for (const m of models) {
    const key = m.min_vram || null;
    by.set(key, [...(by.get(key) ?? []), m]);
  }
  return [...by.entries()].sort(([a], [b]) => (a === null ? 1 : b === null ? -1 : b - a));
}

/** A colour a rung, the same in its separator and its place on the range. */
function rungColour(rungs: number[], rung: number | null): string {
  if (rung === null) return "var(--muted)";
  const i = rungs.indexOf(rung);
  return `hsl(${Math.round(220 - (i / Math.max(rungs.length - 1, 1)) * 200)} 60% 50%)`;
}

/** Two handles on one track, over the catalogue's practical cards: the lowest and highest
 * shown. Two range inputs laid on each other, each thumb live and the track not. */
function RungRange({ rungs, range, onChange }: {
  rungs: number[];
  range: [number, number];
  onChange: (r: [number, number]) => void;
}) {
  const [lo, hi] = range;
  return (
    <div className="rungrange" aria-label="practical card range">
      <div className="rungtrack">
        {/* The span chosen, centre of one handle to the other's (16px handles). */}
        <div className="rungfill" style={{
          left: `calc(8px + (100% - 16px) * ${rungs.length > 1 ? lo / (rungs.length - 1) : 0})`,
          width: `calc((100% - 16px) * ${rungs.length > 1 ? (hi - lo) / (rungs.length - 1) : 0})` }} />
        <input type="range" min={0} max={rungs.length - 1} step={1} value={lo} aria-label="smallest card"
               onChange={(e) => onChange([Math.min(Number(e.target.value), hi), hi])} />
        <input type="range" min={0} max={rungs.length - 1} step={1} value={hi} aria-label="largest card"
               onChange={(e) => onChange([lo, Math.max(Number(e.target.value), lo)])} />
      </div>
      <div className="rungticks">
        {rungs.map((r, i) => (
          <span key={r} className={i >= lo && i <= hi ? "on" : ""} style={{ color: i >= lo && i <= hi ? rungColour(rungs, r) : undefined }}>{r}</span>
        ))}
      </div>
      <span className="quiet">practical card, GB: {rungs[lo]}{hi !== lo ? ` to ${rungs[hi]}` : ""}</span>
    </div>
  );
}

const billions = (n: number) => `${n >= 10e9 ? Math.round(n / 1e9) : (n / 1e9).toFixed(1)}B`;

/** What makes a handle unusable, as the store would say (store/ids.py), or null. */
/** A handle for a model: the part of its name after the publisher's -- gemma-4-26B-A4B-it
 * for google/gemma-4-26B-A4B-it -- with anything a handle cannot hold made a '-'. */
/** What a model takes besides text, as a person choosing would say it: one input each, as
 * more are offered (`inputs.py` -- images now; video and audio are kept off). */
export const FEATURE_LABELS = { tools: "use tools", reasoning: "reason", vision: "take images" } as const;
const FEATURE_HINTS: Record<string, string> = {
  tools: "call tools, by the tool parser the catalogue names",
  reasoning: "think before answering, by the reasoning parser the catalogue names",
  vision: "take images, held to about 1 megapixel each -- what its vision tower is profiled for; "
    + "video and audio, where the model takes them, are kept off",
};
/** What a speculator is for, and where it does not pay: chosen by hand until fitting can be
 * trusted to choose (the user's sweeps, `untwisted spec-sweep`, 2026-12-22). */
const SPECULATOR_HINT = "faster replies to one or two requests at a time, most on dense models; "
  + "little or a loss at high concurrency, and on MoE models with experts in host RAM";

export function specLabel(m: { method?: string; model?: string }): string {
  return `${m.method ?? "draft"} ${m.model ?? "(its own head)"}`;
}

/** vLLM's processor cache with images on, GiB: kept twice (`inputs.PROCESSOR_CACHE_GIB`). */
const PROCESSOR_CACHE_GIB = 0.5;

export function suggestedHandle(model: string): string {
  return (model.split("/").pop() ?? "").replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 64);
}

export function handleIssue(handle: string): string | null {
  if (!handle) return null;
  if (handle.length > 64) return "at most 64 characters";
  if (!/^[A-Za-z0-9._-]+$/.test(handle)) return "letters, digits, '.', '_' and '-' only";
  if (/^[a-z]+_[0-9a-f]{12}$/.test(handle)) return "shaped like an id; choose another";
  return null;
}

/** What the guide knows of the box: what its decisions are made from, and a check that
 * none of it reads wrong. */
function BoxLine({ box, slot }: { box: Box; slot?: BoxSlot }) {
  const gpus = slot ? box.gpus.filter((g) => slot.gpus.includes(g.index)) : box.gpus;
  const parts = gpus.map((g) => {
    const link = box.observations[`link:gpu${g.index}`];
    return `GPU ${g.index} ${g.name} ${g.total_gib.toFixed(1)} GiB`
      + (link ? `, link ${link.uva_gbps} GB/s` : "");
  });
  // The disk the model cache is on now: one measured before a move is another's.
  const disk = box.cache_disk ? box.observations[box.cache_disk] : undefined;
  return (
    <p className="quiet boxline" title="measured on this box; links and disks once a survey or fit has needed them">
      This box: {parts.join(" · ")}
      {box.memory && ` · host RAM ${box.memory.total_gib} GiB, ${box.memory.available_gib} free`}
      {disk ? ` · model cache's disk ${disk.gbps} GB/s${disk.direct ? "" : " (buffered)"}` : " · model cache's disk not yet measured"}
    </p>
  );
}

/** A number typed as people type them: it may be empty, or half-written, while they do;
 * the value moves only when it reads as a number in range, and snaps back if left otherwise. */
function NumberField({ value, onChange, min, max, step = 1, disabled }: {
  value: number;
  onChange: (v: number) => void;
  min?: number;
  max?: number;
  step?: number;
  disabled?: boolean;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const valid = (t: string) => {
    const n = Number(t);
    return t.trim() !== "" && Number.isFinite(n) && (min == null || n >= min) && (max == null || n <= max);
  };
  return (
    <input type="number" inputMode="decimal" value={text} min={min} max={max} step={step}
           disabled={disabled}
           onChange={(e) => {
             setText(e.target.value);
             if (valid(e.target.value)) onChange(Number(e.target.value));
           }}
           onBlur={() => setText(String(value))} />
  );
}

/** What to maximize above the bounds, in order: each on or off, and moved up or down. */
function Priorities({ prefer, offered, onChange }: {
  prefer: string[];
  offered: readonly string[];
  onChange: (p: string[]) => void;
}) {
  const off = offered.filter((p) => !prefer.includes(p));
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
          {i + 1}. {PRIORITY_LABELS[p] ?? p}
          <button disabled={i === 0} onClick={() => move(i, -1)} title="higher">↑</button>
          <button disabled={i === prefer.length - 1} onClick={() => move(i, 1)} title="lower">↓</button>
          <button onClick={() => onChange(prefer.filter((x) => x !== p))} title="drop">×</button>
        </span>
      ))}
      {off.map((p) => (
        <button key={p} className="add" onClick={() => onChange([...prefer, p])}>+ {PRIORITY_LABELS[p] ?? p}</button>
      ))}
    </div>
  );
}

/** Every quant a rule's survey predicted, best first: what each can do in the slot at best,
 * or why nothing. A row shows that quant's grid. */
function QuantTable({ points, choice, metric, shown, onShow, cached }: {
  points: Point[];
  choice: Point | null;
  metric: string;
  shown: string | null;
  onShow: (q: string) => void;
  /** The quants downloaded already: the rest are a download before they serve. */
  cached: Set<string>;
}) {
  const quants = [...new Map(points.filter((p) => p.quant).map((p) => [p.quant!, p])).values()];
  const precision = (d: string) => KV_DTYPES.indexOf(d as (typeof KV_DTYPES)[number]);
  return (
    <table className="quants">
      <thead><tr><th>quant</th><th>quality ({metric})</th><th>downloaded</th><th>best it can do here</th></tr></thead>
      <tbody>
        {quants.map((q) => {
          const ok = points.filter((p) => p.quant === q.quant && p.feasible)
            .sort((a, b) => precision(a.kv_cache_dtype) - precision(b.kv_cache_dtype) || b.context - a.context);
          // Why not, where it matters: at the shortest context the bounds allow.
          const why = points.filter((p) => p.quant === q.quant && !p.feasible && !p.why?.startsWith("below the"))
            .sort((a, b) => a.context - b.context)[0]?.why;
          return (
            <tr key={q.quant} onClick={() => onShow(q.quant!)}
                className={[q.quant === shown ? "shown" : "", q.quant === choice?.quant ? "chosen" : "",
                            ok.length ? "ok" : "no"].join(" ").trim()}>
              <td>{q.quant}</td>
              <td>{formatMetric(metric, q.quality)}</td>
              <td>{cached.has(q.quant!) ? "yes" : <span className="quiet">no</span>}</td>
              <td>{ok.length ? `${kvLabel(ok[0].kv_cache_dtype)} KV, up to ${k(Math.max(...ok.map((p) => p.context)))}`
                : why ?? "nothing within the bounds"}{q.quant === choice?.quant ? " · chosen" : ""}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
