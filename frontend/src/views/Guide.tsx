// From what someone wants to an intent a slot can serve (docs/design/intents.md, "Bounds and
// priorities"). A survey measures what the slot can do with the model, in as few starts as it
// can, and predicts the rest; every change to the bounds after that is arithmetic on the manager, so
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
import { k, KV_DTYPES, kvLabel, performanceOf } from "../names";
import { Modes } from "./Modes";
import { type QuantMode, QuantRule, type Rule } from "./QuantRule";
import { DEFAULT_PRIORITIES, PriorityList, type PriorityItem } from "../components/PriorityList";
import { defaultBits } from "../components/QualityEditor";
import { ItemsMet } from "../components/ItemsMet";
import { FitPanel } from "./FitView";
import { guardLeaving, leave } from "../leave";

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
  /** The fit chooses the speculator, none among them -- only beside none chosen by hand. */
  chooseSpeculator?: boolean;
  /** What to reach for, in order (`docs/design/priorities.md`). */
  priorities?: PriorityItem[];
  /** The least context a fit is kept with, set in Advanced: null for its use's. */
  floorContext?: number | null;
  /** An edit's choices as the intent stood when opened (`chosen`): leaving with others is
   * asked about first. */
  origin?: string | null;
}

/** What a draft chooses, for telling an edit changed from one left as opened: not where the
 * page is, nor what the guide settles by itself as it reads -- a revision under a rule, the
 * family an exact quant is not ruled by. */
function chosen(d: Draft): string {
  const exact = d.quantMode === "exact";
  return JSON.stringify([
    d.model, d.handle.trim(), d.name.trim(), d.quantMode, exact ? [d.quant, d.revision] : [d.rule, d.lines],
    d.features, d.offloadGib, d.offloadVision, d.bounds, d.pinned, [...d.modes].sort(), d.degraded ?? 0,
    d.minSlotGib ?? 0, d.steadySlowdown ?? 0.02, d.speculator ?? null, !!d.chooseSpeculator,
    // Last, these two: what a fit's own grid can be chosen from again by (`listDraft`).
    d.priorities ?? null, d.floorContext ?? null,
  ]);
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
  // A new intent's speculator is the fit's to choose: performance is reached for as an item.
  chooseSpeculator: true,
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
  const draft: Draft = {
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
    chooseSpeculator: !!(req as { choose_speculator?: boolean }).choose_speculator,
    // Its list -- its own, or as its bounds say it: the manager says either.
    priorities: req.priorities ?? DEFAULT_PRIORITIES,
    floorContext: req.floor_context ?? null,
    // On the last pane, where it is fitted: an edit seldom starts from the model.
    pane: "fit",
  };
  return { ...draft, origin: chosen(draft) };
}

/** The model a new intent part made in the guide is of, or null: "add new model" offers to
 * resume it rather than silently landing in it. */
export function newModelInProgress(): string | null {
  return loadDraft(DRAFT).model || null;
}

/** Start the guide's new intent afresh, from anywhere: what was part made goes. */
export function startNewModel() {
  window.dispatchEvent(new CustomEvent("untwisted:new-intent"));
  window.location.hash = "#/new";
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
          quantMode, rule, lines } = draft;
  const [error, setError] = useState<string | null>(null);
  // What a new intent starts with, as the manager has it -- this page's copy until it says,
  // or if it cannot. A draft whose list is not yet its own follows it: changed on the
  // manager, the next new model starts from the new.
  const [defaults, setDefaults] = useState<PriorityItem[]>(DEFAULT_PRIORITIES);
  useEffect(() => { api.defaultPriorities().then((d) => d.length && setDefaults(d)).catch(() => {}); }, []);
  const priorities = draft.priorities ?? defaults;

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
  // Revisions whose sizes are still being read: the quant pane says so while any are.
  const [sizing, setSizing] = useState(0);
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
      setSizing(r.revisions.length);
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
        setSizing((n) => Math.max(n - 1, 0));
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
  // The model the hub's list is of: for a render after another is chosen, still the last's.
  const [hubOf, setHubOf] = useState<string | null>(null);
  /** The adapter a chosen mode uses, if any: a catalogue mode's LoRA, or the LoRA a browsed
   * one is -- a `hub:` reference, or a mode made from one since the catalogue was read. */
  const loraOf = (id: string) => (id.startsWith(HUB) ? id
    : catalogue.find((m) => m.name === model)?.entries.mode?.find((x) => x.id === id)?.lora
      ?? (hub?.loras.some((l) => l.mode === id) ? id : undefined));
  /** What a chosen mode is called. */
  const modeName = (id: string) =>
    catalogue.find((m) => m.name === model)?.entries.mode?.find((x) => x.id === id)?.name
      ?? hub?.loras.find((l) => l.mode === id || HUB + l.repo === id)?.name ?? id;
  // Fewer adapters chosen than a batch was to mix: it can mix no more than there are --
  // concurrency's figure, in the list (the user, 2026-12-30).
  const loraCount = Math.max(new Set(draft.modes.map(loraOf).filter(Boolean)).size, 1);
  // Only once every chosen mode's adapter, or that it has none, is known: a mode made from a
  // hub adapter is one only the hub's list says, and before it comes the count reads 1 --
  // a draft resumed on a reload had its batch cut to that, and an edit saved it so.
  const catalogueModes = catalogue.find((m) => m.name === model)?.entries.mode ?? [];
  const adaptersKnown = catalogue.length > 0 && ((hub !== null && hubOf === model) || draft.modes.every((id) =>
    id.startsWith(HUB) || catalogueModes.some((x) => x.id === id)));
  useEffect(() => {
    if (!adaptersKnown) return;
    setDraft((d) => {
      const items = d.priorities ?? DEFAULT_PRIORITIES;
      const over = items.some((p) => p.attribute === "concurrency" && !p.best
        && ((p.target as { loras?: number }).loras ?? 1) > loraCount);
      return !over ? d : { ...d, priorities: items.map((p) => {
        if (p.attribute !== "concurrency" || p.best) return p;
        const t = { ...(p.target as { loras?: number }) };
        if (loraCount > 1) t.loras = Math.min(t.loras ?? 1, loraCount); else delete t.loras;
        return { ...p, target: t };
      }) };
    });
  }, [loraCount, adaptersKnown]);
  const [evals, setEvals] = useState<Evals | null>(null);
  const [ladders, setLadders] = useState<Ladder[]>([]);
  const [loras, setLoras] = useState<Loras | null>(null);
  const [selected, setSelected] = useState<Selected | null>(null);
  // The model's quants being read: on a fresh cache, from the hub -- a while, with nothing
  // to show for it until they come.
  const [readingQuants, setReadingQuants] = useState(false);
  useEffect(() => {
    setEvals(null);
    setLadders([]);
    setReadingQuants(!!model);
    setLoras(null);
    setHub(null);
    setFacts(null);       // the last model's quant: nothing to say of this one
    if (!model) return;
    // Every adapter's rank, read ahead: a mode's cost is known before it is chosen.
    api.loras(model).then(setLoras).catch(() => setLoras(null));
    api.hubLoras(model).then((h) => { setHub(h); setHubOf(model); }).catch(() => setHub(null));
    // The family the rule chooses within: EXL3 where there is one -- what this serves best.
    let current = true;
    api.quants(model).then((found) => {
      if (!current) return;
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
    }).catch((e) => setError(e.message)).finally(() => { if (current) setReadingQuants(false); });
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
    return () => { current = false; };
  }, [model]);

  const quantFamilies = [...new Set(ladders.map((l) => l.family).filter((f): f is string => !!f))];
  const familyLadders = ladders.filter((l) => l.family === rule.family);
  const bitsOffered = useMemo(() => [...new Set(familyLadders
    .filter((l) => !lines || lines.includes(l.id))
    .flatMap((l) => l.revisions.map((r) => r.bits).filter((b): b is number => b != null)))]
    .sort((a, b) => a - b), [familyLadders, lines]);
  const narrowed = lines ? { quants: lines } : {};
  const select: Select | null = !rule.family ? null
    // Every quant of the lines named: how good is the list's quality items' to reach for,
    // no floor or limit here (docs/design/priorities.md).
    : quantMode === "bits" ? { by: "bits", family: rule.family, min_bits: 0, ...narrowed }
    : quantMode === "evals" ? { by: "evals", ...rule, limits: [], ...narrowed } : null;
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
  const [readingFacts, setReadingFacts] = useState(false);
  useEffect(() => {
    if (quantMode === "exact") {
      setFacts(revision ? sizes[revision] ?? null : null);
      return;
    }
    const repo = top && entry?.entries.quant.find((q) => q.id === top.quant_id)?.repo;
    if (!top || !repo) return;
    let current = true;
    setReadingFacts(true);
    api.facts(repo, top.revision).then((f) => current && setFacts(f.summary)).catch(() => {})
      .finally(() => current && setReadingFacts(false));
    return () => { current = false; setReadingFacts(false); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [quantMode, revision, sizes, top?.quant_id, top?.revision]);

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
  // LoRAs one batch may mix: the list's concurrency item's (`requirements.batch_loras`).
  const batchLoras = (priorities
    .find((p) => p.attribute === "concurrency" && !p.best)?.target as { loras?: number } | undefined)?.loras ?? 1;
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
  // The context no fit is kept below: the intent's own, else its use's -- and a cell chosen
  // by hand raises it to that cell's, as it did the bounds' floor.
  const floorContext = draft.pinned
    ? Math.max(draft.pinned.point.context, draft.floorContext ?? 0) : draft.floorContext ?? null;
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
      // The bounds' figure kept in step with the list's, which is the one read.
      at_least: { ...bounds.at_least, loras: Math.min(batchLoras, bounds.at_least.sequences) },
      features: { ...wanted, max_pixels: null },
      offload: families.length && offloadTotal > 0 ? { gib: offloadTotal, families }
                                                   : { gib: 0, families: [] },
      degraded: draft.degraded ?? 0,
      min_slot_gib: draft.minSlotGib ?? 0,
      steady_slowdown: draft.steadySlowdown ?? 0.02,
      speculator,
      choose_speculator: !speculator && !!draft.chooseSpeculator && specModels.length > 0,
      priorities,
      floor_context: floorContext,
    };
  };
  // What the survey measured: the quant choice, and the modes -- whose adapters take VRAM.
  const surveyKey = JSON.stringify([...(quantMode === "exact" ? [model, "exact", quant, revision]
    : [model, quantMode, rule.family]), [...draft.modes].sort(), speculator,
    !speculator && !!draft.chooseSpeculator]);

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
      api.evaluate(survey.id, { ...bounds, priorities,
                                floor_context: floorContext,
                                ...(ruled ? { select, quants: pinnedQuant ? [pinnedQuant] : null } : {}) })
        .then(setEvaluation).catch((e) => setError(e.message));
    }, 120);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bounds, survey, selectKey, pinnedQuant, priorities, floorContext]);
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
  const save = async (andFit: boolean, to = "#/models") => {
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
        leave(`#/fit/${encodeURIComponent(intent.id)}`);
      } else {
        leave(to);      // made or saved: back where it began, or where it was leaving for
      }
      return true;
    } catch (e) {
      setKeepError((e as Error).message);
      return false;
    }
  };

  // An edit left with changes unsaved -- the navigation, a link, back: asked, save or
  // discard, before going (the user, 2026-12-30). Where it was going, while asked.
  const [leaving, setLeaving] = useState<string | null>(null);
  const dirty = edit && !!draft.editing && !!draft.origin && draft.origin !== chosen(draft);
  // Of what changed, the list and its floor -- which each slot's fit can say, choosing from
  // its own grid again -- and anything else, which needs a refit (`chosen`, its last two).
  const listDraft = (() => {
    if (!dirty || !draft.origin) return null;
    const was = JSON.parse(draft.origin) as unknown[];
    const now = JSON.parse(chosen(draft)) as unknown[];
    const same = (a: unknown[], b: unknown[]) => JSON.stringify(a) === JSON.stringify(b);
    if (same(was.slice(-2), now.slice(-2))) return null;
    // A new handle or name changes nothing measured.
    const rest = (a: unknown[]) => a.filter((_, i) => i !== 1 && i !== 2 && i < a.length - 2);
    return { priorities, floor_context: floorContext,
             otherChanged: !same(rest(was), rest(now)) };
  })();
  const dirtyNow = useRef(dirty);
  dirtyNow.current = dirty;
  useEffect(() => {
    if (!edit) return;
    guardLeaving((to, from) => {
      const page = (h: string) => h.replace(/^#\/?/, "").split("/")[0];
      if (page(from) !== "edit" || page(to) === "edit" || !dirtyNow.current) return false;
      setLeaving(to);
      return true;
    });
    return () => guardLeaving(null);
  }, [edit]);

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

  // "Add new model" asked to start over, not resume what was part made.
  useEffect(() => {
    if (edit) return;
    const fresh = () => reset();
    window.addEventListener("untwisted:new-intent", fresh);
    return () => window.removeEventListener("untwisted:new-intent", fresh);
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
  /** An edit's choices back as the model is saved, on the pane it is on. */
  const undoChanges = async () => {
    const editing = draft.editing;
    const intent = (await api.intents()).find((i) => i.id === editing);
    if (intent) setDraft((d) => ({ ...draftOf(intent as Parameters<typeof draftOf>[0]), pane: d.pane, slot: d.slot }));
  };
  const reset = () => {
    setDraft({ ...FRESH, slot });
    setSurvey(null);
    setEvaluation(null);
    setProgress([]);
    surveyId.current = null;
  };

  // What the quant pane is still reading, if anything: on a fresh cache each is the hub's,
  // and the pane sat empty or half-filled for a while with no word of why.
  const quantReading = readingQuants ? `reading ${model}'s quants`
    : quantMode === "evals" && !evals ? "reading its eval set"
    : quantMode !== "exact" && select && !selected ? "finding the quants the rule allows"
    : quantMode === "exact" && quant && !revisions ? `reading ${quant}'s revisions`
    : quantMode === "exact" && sizing > 0 ? `reading revision sizes, ${sizing} to go`
    : quantMode !== "exact" && readingFacts ? "reading the size of the best it allows"
    : null;

  // -- the panes -------------------------------------------------------------------------
  const modes = entry?.entries.mode ?? [];
  const PANES = [
    { id: "model", title: "Model" },
    { id: "use", title: "Use" },
    ...(modes.length || hub?.loras.length ? [{ id: "modes", title: "Modes" }] : []),
    { id: "quality", title: "Quant" },
    { id: "priorities", title: "Priorities" },
    { id: "advanced", title: "Advanced" },
    { id: "fit", title: "Fit" },
  ];
  // A draft kept from before the Fit pane took Explore's place: that one.
  const paneNow = draft.pane === "explore" ? "fit" : draft.pane;
  const at = Math.max(PANES.findIndex((p) => p.id === paneNow), 0);
  const go = (id: string) => update({ pane: id });
  // Where each bound a compromise would change is set.
  const paneOf: Record<string, string> = {
    context: "priorities", kv_reserve: "priorities", slowdown: "priorities", exclude: "advanced",
    offload: "advanced",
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
      {leaving !== null && (
        <div className="modalback" onClick={(e) => { if (e.target === e.currentTarget) setLeaving(null); }}>
          <div className="modal" role="dialog" aria-modal="true" aria-label="unsaved changes">
            <div className="modalhead"><h3>Unsaved changes to {draft.name || draft.handle}</h3></div>
            <p>Save them before leaving, or discard them?</p>
            {keepError && <p className="error">{keepError}</p>}
            <div className="row">
              <Act className="primary" disabled={!handle || !!handleProblem}
                   run={async () => { if (await save(false, leaving)) setLeaving(null); }}>Save</Act>
              <button onClick={() => { const to = leaving; setLeaving(null); reset(); leave(to); }}>Discard</button>
              <button className="add" onClick={() => setLeaving(null)}>keep editing</button>
            </div>
          </div>
        </div>
      )}
      {error && <p className="error">{error}</p>}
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
        {draft.editing ? (
          // An edit put back as the model stands -- not emptied, which left no model to edit.
          <Act className="add" disabled={!dirty} run={undoChanges}
               title="every choice back as the model is saved">undo changes</Act>
        ) : (
          <button className="add" onClick={reset} title="start again">start again</button>
        )}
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
        </>}
      </>)}

      {(modes.length > 0 || !!hub?.loras.length) && pane("modes", <>
        <h2>Modes</h2>
        <Modes modes={modes} entries={entry?.entries ?? {}} loras={loras} hub={hub} chosen={draft.modes}
               onChange={(m) => update({ modes: m })} batch={batchLoras} moe={moe}
               model={model} onHubChange={() => api.hubLoras(model).then(setHub).catch(() => {})}
               family={quantMode === "exact" ? ladders.find((l) => l.name === quant)?.family ?? "" : rule.family} />
        {loraIds.length > 1 && (
          <p className="quiet">How many of these adapters one batch may mix is concurrency's, in the priorities.</p>
        )}
      </>)}

      {pane("quality", <>
        <h2>Quant</h2>
        <p className="quiet">
          The quants it may use: the one hard choice. How good a quant to reach for is the priorities'.
        </p>
        {quantReading && <p className="quiet"><span className="spinner" aria-hidden />{quantReading}…</p>}
        {model && (
          <QuantRule mode={quantMode} onMode={changeMode} families={quantFamilies} ladders={familyLadders}
                     lines={lines} onLines={(l) => update({ lines: l })}
                     rule={rule} onRule={(r) => update({ rule: r })} evals={evals} selected={selected}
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

      {pane("priorities", <>
        <h2>Priorities</h2>
        <p className="quiet">
          What to reach for, top to bottom. Each is met as far as its target before the next is
          considered, and the one at the bottom takes whatever the slot has left -- so the same
          model fits a small card as well as a large one, getting more of the list on the larger.
          Nothing here is a hard limit; the quant above is the one choice that is.
        </p>
        <PriorityList items={priorities} defaults={defaults}
                      onChange={(items) => update({ priorities: items })}
                      contexts={contextChoices}
                      measures={evals?.available ? ["bpw", "kld", "retention", "confident_errors"] : ["bpw"]}
                      adapters={draft.modes.filter(loraOf).map(modeName)}
                      quality={{ bits: bitsOffered, defaultBits: defaultBits(params?.total),
                                 members: evals?.available ? evals.checkpoints : undefined,
                                 use: rule.use, family: rule.family }} />
        <p className="quiet">
          Performance is decode at one request, against the model with every weight in VRAM. A fit
          says, for each slot, which of these it met and which fell short.
        </p>
      </>)}

      {pane("advanced", <>
        <h2>Advanced</h2>
        <p className="quiet">Choices with good defaults, for when they matter.</p>
        {specModels.length > 0 && (
          <div className="row">
            <label title={SPECULATOR_HINT}>Speculative decoding
              <select aria-label="speculative decoding"
                      value={speculator ? specModels.indexOf(specOf(speculator)!) : draft.chooseSpeculator ? -2 : -1}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        const m = specModels[v];
                        update({ speculator: m ? { method: m.method, model: m.model } : null,
                                 chooseSpeculator: v === -2 });
                      }}>
                <option value={-2}>chosen by the fit</option>
                <option value={-1}>none, ever</option>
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
        <div className="row">
          <label>Never keep a fit with less context than
            <select aria-label="context floor" value={draft.floorContext ?? 0}
                    onChange={(e) => update({ floorContext: Number(e.target.value) || null })}>
              <option value={0}>the default for {rule.use === "agentic" ? "agent work, 24K" : "conversation, 8K"}</option>
              {CONTEXTS.filter((c) => c <= maxContext).map((c) => <option key={c} value={c}>{k(c)}</option>)}
            </select>
            <span className="hint">
              The one context limit: a slot that cannot hold even this is not fitted at all. Agent work needs
              more to be usable -- a harness spends several thousand tokens before a session starts.
            </span>
          </label>
          {moe && (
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
          )}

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
          <label>Hold steady within (points of performance)
            <input type="number" min={0} max={25} step={0.5} value={Math.round((draft.steadySlowdown ?? 0.02) * 1000) / 10}
                   onChange={(e) => {
                     const v = Number(e.target.value);
                     if (Number.isFinite(v) && v >= 0 && v <= 25) update({ steadySlowdown: v / 100 });
                   }} />
            <span className="hint">
              How near its performance target a fit holds what it has: a start short by at most this is kept rather
              than download another quant or leave the last fit's choice, and a prediction must be this much better
              to move a refit. 0 does exactly what the list says; more spares downloads and storage for a little speed.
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

      {pane("fit", <>
        <h2>Fit</h2>
        {/* Fitting the intent as saved -- with unsaved changes, saved first -- and what each
            slot's fit found (the user, 2026-12-30). */}
        {draft.editing && <FitPanel id={draft.editing} saveFirst={dirty ? () => save(true) : null}
                                    draft={listDraft} />}
        {/* The intent's own, and kept with it: settled here with or without a survey, which
            only shows what each order would choose. */}
        <details className="preview" open={!draft.editing || !!survey}>
        <summary><h3 className="section inline">Preview a slot</h3>
          <span className="quiet"> -- without fitting</span></summary>
        <p className="quiet">
          What all of the above can be in a slot. One engine start, measured, and every other setting
          predicted from it, so you can see whether it is achievable and what it would get. A fit does
          the same with more starts, and keeps what holds -- and a fit of this slot within two hours,
          as previewed, takes the preview's start as its own.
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
                 title="as few starts as it takes, of a downloaded quant if the rule allows one; every other quant predicted from them">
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
                  {(evaluation.choice.slowdown != null || evaluation.choice.speedup) &&
                    `, ~${performanceOf(evaluation.choice)} of base`}
                  {evaluation.choice.speedup ? ` with its speculator's ${evaluation.choice.speedup}x` : ""}
                  <span className="quiet"> -- or choose another cell</span>
                </p>
              ) : null}
              {evaluation.choice && evaluation.items && evaluation.items.length > 0 && (
                <ItemsMet items={evaluation.items} />
              )}
              {!evaluation.choice && evaluation.compromises.length > 0 && (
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
                </div>
              )}
            </>
          )}
        </div>
        {/* Never waiting on a survey: one need not be run -- the way straight to fitting
            above wants a handle -- and editing, one change need not cost a start. */}
        </details>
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
            {/* Editing, the fit above saves first: one way to fit, not two. */}
            {!draft.editing && (
              <Act disabled={!handle || !!handleProblem} run={() => save(true)}>Create and fit</Act>
            )}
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
/** What a speculator is for, and where it does not pay (the user's sweeps, `untwisted
 * spec-sweep`, 2026-12-22) -- chosen by hand, or by the fit as performance asks
 * (docs/design/priorities.md, step 5). */
const SPECULATOR_HINT = "faster replies to one or two requests at a time, most on dense models; "
  + "little or a loss at high concurrency, and on MoE models with experts in host RAM. Chosen by "
  + "the fit, it is one way to reach a performance item: tried only where the list could gain "
  + "from it, never a drafter that would have to be downloaded";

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
