// The manager's API, typed from its own OpenAPI schema (`npm run api` regenerates
// schema.ts). Endpoints that answer with plain dicts are typed here by hand, as narrowly as
// the views need -- each is a place the schema could say more.
import type { PriorityItem } from "../components/PriorityList";
import type { components } from "./schema";

export type Engine = components["schemas"]["EngineOut"];
export type Intent = components["schemas"]["IntentOut"];
export type Slot = components["schemas"]["SlotOut"];

export interface Point {
  kv_cache_dtype: string;
  context: number;
  feasible: boolean;
  why: string | null;
  token_ms: number | null;
  slowdown: number | null;
  vram_share: number | null;
  kv_tokens: number | null;
  measured: boolean;
  /** With a quant chosen by a rule: which (`Quant@revision`), and its quality. */
  quant?: string | null;
  quality?: number | null;
  /** With a speculator: its speedup at one stream, performance's factor beside the
   * placement's share (`choose.performance`). */
  speedup?: number | null;
}

export interface Compromise {
  bound: string;
  from: unknown;
  to: unknown;
  with: string;
  detail: string;
}

export interface Fit {
  slot: string;
  slot_id: string | null;
  tier: number;
  config: string | null;
  config_id: string | null;
  fitted_at: string;
  stale: string[];
  improvable: string[];
  /** How it falls short though it runs: a slot shrunk within the band, or accepted short. */
  degraded?: string[];
  need_tokens: number | null;
  measured: Record<string, unknown> | null;
  attempts: Record<string, unknown>[];
  points: Point[];
  compromises: Compromise[];
  /** Nothing of it can start in the slot as it stands, and why. */
  unrenderable?: string | null;
  /** What it was measured with, which a change of modes is judged against. */
  lora_rank?: number | null;
  max_loras?: number | null;
  /** Each of the intent's priorities against what it kept (`fit.items_met`). */
  items?: ItemMet[];
  /** What the configuration it kept provides (`fit._provides`). */
  kept?: Kept | null;
  /** The fit this one replaced, judged by the list as it is now; and what changed since. */
  previous?: PreviousFit | null;
  changes?: string[];
}

/** What a fit's configuration provides, as it kept it (`fit._provides`). */
export interface Kept {
  quant?: { quant?: string | null; revision?: string | null } | null;
  context?: number | null;
  sequences?: number | null;
  kv_cache_dtype?: string;
  offload_gib?: number;
  tokens?: number | null;
  slowdown?: number | null;
  speedup?: number | null;
  speculator?: { method?: string; model?: string; name?: string } | null;
  kv_reserve?: number;
  loras?: number;
  throughput?: boolean;
}

/** A slot's fit chosen from again by another list: the choice, each item, what changes. */
export interface FitPreview {
  slot: string;
  slot_id: string | null;
  choice: Point | null;
  items: ItemMet[];
  changes: string[];
  why: string | null;
  beyond: string | null;
}

export interface PreviousFit {
  fitted_at: string;
  config: string | null;
  kept: Record<string, unknown> | null;
  attempts: Record<string, unknown>[];
  items: ItemMet[];
}

/** A priority against what a fit kept: met, short, or nothing to meet (null) -- a best
 * possible item, or a figure not known. */
export interface ItemMet {
  n: number;
  item: { attribute: string; target?: unknown; best?: boolean; measure?: string };
  said: string;
  achieved: unknown;
  achieved_said: string;
  met: boolean | null;
  estimated: boolean;
}

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

/** A file an update changes, among those its component reads. */
export interface UpdateFile {
  path: string;
  change: "added" | "removed" | "modified";
  old_size: number | null;
  new_size: number | null;
}

/** One component in use against the hub (`uses.py`): the commit it is held to, the hub's,
 * and which files it reads changed between them. */
export interface UpdateRow {
  key: string;
  kind: "weights" | "tables" | "draft" | "tokenizer" | "base_template" | "template" | "lora";
  repo: string;
  /** The branch it follows. */
  ref: string;
  held: string | null;
  hub: string | null;
  used_by: string[];
  /** Whether taking it wants the fits on it refitted. */
  weights: boolean;
  /** What approving moves; "fixed" where the catalogue names the commit. */
  target: "ref" | "template" | "hub_lora" | "fixed";
  /** What of the repo is read: paths, or patterns. A template's own file first. */
  reads: string[];
  changed: UpdateFile[];
  /** The hub has dropped the held commit: history rewritten under it. */
  gone: boolean;
  error: string | null;
  approved: { commit?: string; at: number; downloading?: string | null } | null;
}

export interface UpdateBucket {
  name: string; source: string; changed: boolean; error: string | null;
  approved: { at: number } | null;
}

/** What the last check for updates found of what is in use (`cache-freshness`). */
export interface Updates {
  state: "never" | "checking" | "done";
  of?: number;
  checked_at?: number;
  components: UpdateRow[];
  buckets: UpdateBucket[];
}

export interface UpdateCommit {
  id: string; title: string; message: string; authors: string[]; date: string | null;
}

export interface UpdateReview extends UpdateRow {
  /** Newest first, back to the held commit. */
  commits: UpdateCommit[];
  /** Whether the held commit was found in the branch's history. */
  found: boolean;
}

/** What fits learned of a base model and believe now, each where it was learned. */
export interface Learned {
  model: string;
  refused: { what: string; key: string; kind: "kv" | "quant"; why: string | null;
             software: string | null; hardware: string | null }[];
  backend: { software: string | null; hardware: string | null; costs: Record<string, number>;
             /** The attention backend each KV type got, as starts' logs said. */
             backends?: Record<string, string>;
             /** With a drafter: its backend's cost besides, kept apart. */
             draft_costs?: Record<string, number>;
             /** A speculator's backends: Triton refusing the target, by KV type; and each
              * drafter's backend given unforced, and the types Triton refuses it with. */
             speculation?: { triton_refused?: string[];
                             drafters?: Record<string, { seen?: Record<string, string>; refused?: string[] }> } }[];
}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const r = await send(method, path, body);
  return (r.status === 204 ? undefined : await r.json()) as T;
}

async function send(method: string, path: string, body?: unknown): Promise<Response> {
  const r = await fetch(path, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!r.ok) {
    let detail = r.statusText;
    try {
      const j = await r.json();
      detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* not JSON: the status text will do */
    }
    // A login that ended -- expired, or logged out elsewhere: back to the login page,
    // except for the asking itself.
    if (r.status === 401 && !path.startsWith("/api/auth/")) {
      window.dispatchEvent(new CustomEvent("untwisted:logged-out"));
    }
    throw new ApiError(r.status, detail);
  }
  return r;
}

/** A model that could be started by hand now, and the free slots its fits allow. */
export interface Startable { intent: string; handle: string; name: string; slots: { slot: string; slot_id: string | null; config: string }[] }

/** A fit waiting for the one running to end. `slots` null for every slot. */
export interface QueuedFit { id: string; intent: string; name: string; slots: string[] | null; queued_at: number }

/** An intent wanting fits: never fitted (every slot), or stale on some slots. */
/** A slot's fit, as a run of the regression suite compares it (`regress.summary`). */
export interface RegressSummary {
  fitted_at: string; kept: boolean; quant: string | null; kv_cache_dtype: string | null;
  context: number | null; offload_gib: number | null; slowdown: number | null; tokens: number | null;
  starts: number; downloaded: string[] | null; hindered: string[]; seconds: number | null;
}
export interface RegressRun {
  id: string; started_at: number; ended_at: number | null;
  state: "running" | "cancelling" | "done" | "cancelled" | "interrupted";
  counts: { held: number; changed: number; regressed: number };
  items: { intent: string; name: string; handle: string; slot: string; before: RegressSummary | null;
           after?: RegressSummary | null; findings?: { level: "bad" | "note"; what: string }[];
           verdict?: "held" | "changed" | "regressed" }[];
}
export interface RegressState {
  suite: { intent: string; name: string; handle: string; slots: string[] | null }[];
  runs: Omit<RegressRun, "items">[];
}
export interface FitNeed { intent: string; name: string; handle: string; why: "never fitted" | "stale" | "hindered"; slots: string[] }

export interface User { id: string; name: string; created_at: string; last_login_at: string | null }

export interface Me { user: User | { name: string } | null; required: boolean; accounts?: boolean }

export interface ApiKey {
  id: string;
  name: string;
  /** Its first characters, to tell it by: the key itself is shown only when made or reset. */
  shown: string;
  scope: "serve" | "manage";
  user: string | null;
  enabled: boolean;
  /** The models it may use; null for every one. */
  models: { id: string; handle: string | null }[] | null;
  extras: string[];
  created_at: string;
  last_used_at: string | null;
}

export interface Settings {
  on_demand: boolean;
  switch_idle_minutes: number;
  idle_release_minutes: number;
  evals_repo: string;
  evals_dir: string;
  loras_bucket: string;
  loras_dir: string;
  router_requires_key: boolean;
  /** The model kept running whenever a slot that holds it is free: an intent id, or "". */
  default_intent: string;
  /** Which of a model's free slots it starts in: its most capable fit, or the least resources. */
  placement: "best" | "smallest";
  /** What /v1/models says owns each model: some clients probe only for vllm or lmstudio. */
  models_owned_by: string;
  /** The longest reply harnesses are told to expect (/model/info): this share of the context... */
  output_share: number;
  /** ...and never more than this many tokens. A model may set its own. */
  output_cap: number;
}

export interface SpecModel {
  method?: string;
  model?: string;
  num_speculative_tokens?: number;
}

export interface CatalogueModel {
  id: string;
  name: string;
  tool_parser?: string;
  reasoning_parser?: string;
  /** 'agentic' where its publisher positions it for agent work; absent for conversation. */
  use?: "agentic";
  /** A practical minimum card, GiB, in common sizes; absent for one that fits anywhere. */
  min_vram?: number;
  /** Its speculators, as the catalogue lists them: a method, a drafter's repo (none for a
   * head of the model's own), a draft length. */
  spec_models?: SpecModel[];
  entries: {
    quant: { id: string; name: string; repo: string; revisions?: string }[];
    mode?: CatalogueEntry[];
    lora?: CatalogueEntry[];
    chat_template?: CatalogueEntry[];
    sampling?: CatalogueEntry[];
  };
}

/** A catalogue entry: its name, and its own fields as the catalogue states them. */
export interface CatalogueEntry {
  id: string;
  name: string;
  description?: string | null;
  lora?: string;
  chat_template?: string;
  sampling?: string;
  implicit?: string;
  [field: string]: unknown;
}

/** A base model's LoRAs, ranks read ahead, and what LoRA costs it (`GET /api/loras`). */
export interface Loras {
  loras: { id: string; name: string; repo: string; rank: number | null; downloaded: boolean;
           error: string | null; routed_experts?: boolean;
           /** Whether it adapts the embedding or the head; what it carries whole. */
           embed?: boolean; head?: boolean; whole?: string[];
           /** What serving it costs besides VRAM: adapting the head ends prompt logprobs. */
           note?: string;
           /** Why this adapter cannot be served, by quant family -- "all" for every one. */
           refused?: Record<string, string> }[];
  ranks: number[];
  bytes_per_rank: Record<string, number> | null;
  /** Why no adapter can be served, by quant family. */
  refused: Record<string, string>;
  /** Buffers a family's LoRA never allocates. */
  declined?: Record<string, string[]>;
  /** vLLM 0.35: the embedding's and head's buffers only for an adapter of them. */
  embedding_on_demand?: boolean;
}

/** What a model card's front matter says that the hub shows on it as tags, each a list. */
export interface CardMeta {
  pipeline_tag?: string[];
  library_name?: string[];
  tags?: string[];
  datasets?: string[];
  language?: string[];
  license?: string[];
}

/** One repo's LoRA as the hub index lists it (`GET /api/hub-loras`). */
export interface HubLora {
  repo: string;
  /** The mode it would be offered as. */
  name: string;
  category: string | null;
  downloads: number | null;
  likes: number | null;
  trending: number | null;
  /** Created and last modified, as whole days since the Unix epoch. */
  created: number | null;
  modified: number | null;
  /** Its best adapter's config, within the repo. */
  path: string | null;
  rank: number | null;
  /** Whether it brings a template of its own, or only a copy of the base model's. */
  template: "own" | "base" | null;
  /** Whether its mode runs that template: only ever by choice, never for choosing it. */
  template_applied: boolean;
  routed_experts: boolean;
  embed: boolean;
  /** The catalogue mode it is, once chosen by any intent. */
  mode: string | null;
  /** Why it cannot be served: "all", or by quant family. */
  refused: Record<string, string>;
}

export interface HubLoras {
  available: boolean;
  why?: string;
  /** Why the copy in hand may be out of date. */
  stale?: string | null;
  loras: HubLora[];
}

/** One side of a template comparison: its text, or why it could not be read. */
export interface TemplateSide {
  text: string | null;
  why?: string;
  repo: string | null;
  revision?: string | null;
  path?: string | null;
  /** Whether this is the revision engines are held to, or only the repo's current one. */
  pinned: boolean;
}

export interface TemplateCompare {
  base: TemplateSide;
  other: TemplateSide;
}

/** What a mode reference names when it is a LoRA from the hub index, not yet a mode. */
export const HUB = "hub:";

export interface Revisions {
  quant: string;
  repo: string;
  revisions: { revision: string; cached: boolean }[];
}

export interface FactsSummary {
  architecture: string;
  /** With sliding-window layers: what each request at once holds besides its tokens. */
  request_window_gib?: Record<string, number> | null;
  engram_gib?: number;
  vram_gib?: number;
  embedding_gib?: number;
  embedding_on_host?: boolean;
  params?: { total: number; active: number; vision: number; engram: number } | null;
  experts: number | null;
  experts_per_token: number | null;
  max_position_embeddings: number | null;
  weights_gib: number;
  vision_gib: number;
}

export interface BoxSlot {
  id: string | null;
  name: string;
  gpus: number[];
  vram_gib: number;
  /** An engine takes any one of `gpus`, not all of them. */
  any_of?: boolean;
}

export interface Box {
  gpus: { index: number; total_gib: number; name: string }[];
  slots: BoxSlot[];
  memory: { total_gib: number; available_gib: number; limit_gib: number | null } | null;
  observations: Record<string, Record<string, unknown> & { observed_at: string }>;
  /** The observation key of the disk the model cache is on now, e.g. "disk:dev2065". */
  cache_disk?: string | null;
  /** What the engines are built on, as capability levels: vLLM's base release, exllamav3's. */
  software?: { vllm: string | null; exllamav3: string | null };
}

export interface Bounds {
  at_least: { context: number; sequences: number; kv_reserve: number; loras?: number };
  at_most: { slowdown: number };
  exclude: Record<string, string[]>;
  prefer: string[];
}

export interface Features {
  tools: boolean;
  reasoning: boolean;
  vision: boolean;
}

/** A limit on a quality metric: a value, or no worse than another eval member (its label). */
export interface Limit {
  metric: "kld" | "retention" | "confident_errors";
  at_least?: number;
  at_most?: number;
  no_worse_than?: string;
}

export type Select =
  | { by: "bits"; min_bits: number; family?: string; quants?: string[] }
  | { by: "evals"; family: string; use: "agentic" | "chat"; rank_by: string; limits: Limit[];
      quants?: string[] };

export interface Requirements extends Bounds {
  quant: string;
  revision: string;
  select?: Select | null;
  features: Features & { max_pixels: number | null };
  offload: { gib: number; families: string[] };
}

export interface Survey {
  id: string;
  state: "running" | "done" | "nothing" | "failed" | "cancelled";
  model: string;
  slot: string;
  error: string | null;
  attempts: Record<string, unknown>[];
  compromises?: Compromise[];
  /** With a quant rule: the quants it surveyed (`Choice.to_doc`). */
  quants?: Choice[];
  /** What it is doing before its start: choosing quants, reading their facts. */
  planning?: string | null;
}

export interface Choice {
  quant_id: string;
  quant: string;
  revision: string;
  quality: number | null;
  higher_is_better: boolean;
  band: number;
  scores: { label?: string; kld?: number | null; retention?: number | null;
            confident_errors?: number | null; bits?: number | null };
  stale: boolean | null;
  cached?: boolean;
}

export interface EvalMember {
  label: string;
  repo: string;
  revision: string | null;
  engine: string;
  vram_gib: number | null;
  kld: Record<"agentic" | "chat", number | null>;
  retention: number | null;
  retention_interval: [number, number] | null;
  confident_errors: number | null;
  confident_errors_interval: [number, number] | null;
  quant: { id: string; name: string } | null;
  family: string | null;
  stale: boolean | null;
}

export interface Evals {
  available: boolean;
  why?: string;
  model: string;
  checkpoints?: EvalMember[];
}

/** One of a base model's catalogue quants: a ladder of revisions, and its family. */
export interface Ladder {
  id: string;
  name: string;
  repo: string;
  family: string | null;
  revisions: { revision: string; bits: number | null; cached: boolean }[];
}

export interface Selected {
  choices: Choice[];
  left: { label: string; why: string }[];
  why: string | null;
}

export interface Evaluation {
  points: Point[];
  choice: Point | null;
  compromises: Compromise[];
  /** By a list of priorities: each item met or short at the choice. */
  items?: ItemMet[];
  why?: string;
}

/** A card, by UUID: present or not, the space counted as the appliance's, and what its
 * memory has done since the watch was reset (`GET /api/devices`). */
export interface Watched {
  total_gib: number;
  used_gib: number;
  free_gib: number;
  min_free_gib: number | null;
  max_free_gib: number | null;
  unexpected_gib: number;
  max_unexpected_gib: number;
  min_unexpected_gib?: number | null;
  util_pct?: number | null;
  power_w?: number | null;
  temp_c?: number | null;
  p95_unexpected_gib?: number | null;
  /** The most the appliance's own engines used over budget while starting or stopping. */
  max_settling_over_gib?: number;
  since: number;
  samples: number;
}

export interface Device {
  uuid: string;
  name: string | null;
  total_gib: number | null;
  capacity_gib: number | null;
  /** What a default space was worked out from when the card was first seen, until a
   * person sets one: what others held on it then, and the margin kept. */
  capacity_assumed?: { held_gib: number; margin_gib: number } | null;
  present: boolean;
  index: number | null;
  watch: Watched | null;
}

export interface SlotInfo {
  id: string;
  name: string;
  gpus: number[];
  vram_gib: number;
  description: string | null;
  devices: string[];
  share: number | null;
  unusable: string | null;
  engines: number;
  /** An engine takes any one of its cards, not all of them. */
  any_of: boolean;
}

export const api = {
  engines: () => call<Engine[]>("GET", "/api/engines"),
  intents: () => call<Intent[]>("GET", "/api/intents"),
  slots: () => call<Slot[]>("GET", "/api/slots"),
  fits: (intent: string) =>
    call<Fit[]>("GET", `/api/intents/${encodeURIComponent(intent)}/fits`),
  deleteIntent: (id: string) => call<void>("DELETE", `/api/intents/${encodeURIComponent(id)}`),
  stopEngine: (id: string) =>
    call<Engine>("POST", `/api/engines/${encodeURIComponent(id)}/stop`),
  catalogue: () => call<CatalogueModel[]>("GET", "/api/catalogue"),
  revisions: (model: string, quant: string) =>
    call<Revisions>("GET", `/api/revisions?model=${encodeURIComponent(model)}&quant=${encodeURIComponent(quant)}`),
  facts: (repo: string, revision: string) =>
    call<{ summary: FactsSummary }>("GET", `/api/facts?repo=${encodeURIComponent(repo)}&revision=${encodeURIComponent(revision)}`),
  box: () => call<Box>("GET", "/api/box"),
  /** Measure the model cache's disk, and idle cards' links, again. */
  measureBox: () => call<Box & { measured: string[]; skipped_busy_gpus: number[]; no_checkpoint_to_read: boolean }>(
    "POST", "/api/box/measure"),
  startSurvey: (body: { model: string; slot: string | null; requirements: Requirements;
                        modes?: string[] }) =>
    call<{ id: string; slot: string; model: string }>("POST", "/api/surveys", body),
  survey: (id: string) => call<Survey>("GET", `/api/surveys/${encodeURIComponent(id)}`),
  evaluate: (id: string, body: Bounds & { select?: Select | null; quants?: string[] | null;
                                          priorities?: unknown[]; floor_context?: number | null }) =>
    call<Evaluation>("POST", `/api/surveys/${encodeURIComponent(id)}/evaluate`, body),
  evals: (model: string) => call<Evals>("GET", `/api/evals?model=${encodeURIComponent(model)}`),
  devices: () => call<{ wsl: boolean; devices: Device[] }>("GET", "/api/devices"),
  setCapacity: (uuid: string, capacity_gib: number | null) =>
    call<Device>("PATCH", `/api/devices/${encodeURIComponent(uuid)}`, { capacity_gib }),
  resetWatch: (uuid: string | null) => call<unknown>("POST", "/api/devices/watch/reset", { uuid }),
  slotList: () => call<SlotInfo[]>("GET", "/api/slots"),
  addSlot: (body: { name: string; devices: string[]; share: number; description?: string | null; any_of?: boolean }) =>
    call<SlotInfo>("POST", "/api/slots", body),
  editSlot: (ref: string, body: { name?: string; devices?: string[]; share?: number; description?: string; any_of?: boolean }) =>
    call<SlotInfo>("PATCH", `/api/slots/${encodeURIComponent(ref)}`, body),
  deleteSlot: (ref: string) => call<void>("DELETE", `/api/slots/${encodeURIComponent(ref)}`),
  readme: (repo: string) =>
    call<{ repo: string; text: string; meta?: CardMeta }>("GET", `/api/readme?repo=${encodeURIComponent(repo)}`),
  loras: (model: string) => call<Loras>("GET", `/api/loras?model=${encodeURIComponent(model)}`),
  hubLoras: (model: string) => call<HubLoras>("GET", `/api/hub-loras?model=${encodeURIComponent(model)}`),
  hubTemplate: (model: string, repo: string, on: boolean) =>
    call<{ mode: string; template_applied: boolean }>("PUT", "/api/hub-loras/template", { model, repo, on }),
  compareTemplates: (model: string, of: { repo: string } | { entry: string }) =>
    call<TemplateCompare>("GET", `/api/chat-templates/compare?${new URLSearchParams({ model, ...of })}`),
  quants: (model: string) => call<Ladder[]>("GET", `/api/quants?model=${encodeURIComponent(model)}`),
  selectQuants: (body: { model: string; quant?: string | null; select: Select }) =>
    call<Selected>("POST", "/api/quants/select", body),
  download: (repo: string, revision: string) =>
    call<{ key: string; state: string; bytes: number; total: number | null }>(
      "POST", "/api/downloads", { repo, revision }),
  currentFit: () => call<{ intent: string; name: string; state: string;
                           events: { type: string; data: Record<string, unknown> }[] } | null>("GET", "/api/fit"),
  patchIntent: (id: string, body: Record<string, unknown>) =>
    call<Intent>("PATCH", `/api/intents/${encodeURIComponent(id)}`, body),
  forgetHandle: (handle: string) => call<void>("DELETE", `/api/handles/${encodeURIComponent(handle)}`),
  engineLog: (id: string) => call<{ id: string; lines: string[] }>("GET", `/api/engines/${encodeURIComponent(id)}/log`),
  activity: () => call<{ running: Record<string, unknown> | null }>("GET", "/api/activity"),
  storage: () => call<unknown>("GET", "/api/storage"),
  removeStorage: (kind: string, repo: string, commit: string) =>
    call<{ freed: number; note?: string | null }>("DELETE", `/api/storage?kind=${encodeURIComponent(kind)}&repo=${encodeURIComponent(repo)}&commit=${encodeURIComponent(commit)}`),
  /** Stop the fit running -- and with `queued`, empty the queue first, so none starts after. */
  cancelFit: (queued = false) => call<{ cancelled: boolean; unqueued: number }>(
    "POST", `/api/fit/cancel${queued ? "?queued=true" : ""}`),
  previewFit: (intent: string, slot: string) => call<{ slot: string; config_yaml: string; command: string }>(
    "GET", `/api/intents/${encodeURIComponent(intent)}/fits/${encodeURIComponent(slot)}/preview`),
  startable: () => call<Startable[]>("GET", "/api/engines/startable"),
  startIntent: (intent: string, slot: string | null) => call<Engine>("POST", "/api/engines", { intent, slot }),
  importConfig: (name: string, content: string, description?: string | null) =>
    call<{ id: string; name: string }>("POST", "/api/configs/import-yaml", { name, content, description }),
  linkedIntent: (body: { name: string; handle: string; configuration: string }) =>
    call<Intent>("POST", "/api/intents", body),
  deleteConfig: (ref: string) => call<void>("DELETE", `/api/configs/${encodeURIComponent(ref)}`),
  acceptFit: () => call<{ slot: string }>("POST", "/api/fit/accept"),
  createIntent: (body: { name: string; handle: string; model: string; requirements: Requirements;
                         modes?: { mode: string }[] }) =>
    call<Intent>("POST", "/api/intents", body),
  fitQueue: () => call<QueuedFit[]>("GET", "/api/fit/queue"),
  unqueueFit: (id: string) => call<void>("DELETE", `/api/fit/queue/${encodeURIComponent(id)}`),
  fitsNeeded: () => call<FitNeed[]>("GET", "/api/fits/needed"),
  regress: () => call<RegressState>("GET", "/api/regress"),
  putSuite: (items: { intent: string; slots: string[] | null }[]) =>
    call<RegressState>("PUT", "/api/regress/suite", { items }),
  regressRun: (id: string) => call<RegressRun>("GET", `/api/regress/runs/${encodeURIComponent(id)}`),
  startRegress: () => call<RegressRun>("POST", "/api/regress/runs"),
  cancelRegress: (id: string) => call<RegressRun>("POST", `/api/regress/runs/${encodeURIComponent(id)}/cancel`),
  fitAll: () => call<{ fits: { name: string; slots: string[] }[] }>("POST", "/api/fits/all"),
  cleanStorage: () => call<unknown>("POST", "/api/storage/clean"),
  cancelDownload: (repo: string, revision: string) =>
    call<unknown>("POST", "/api/downloads/cancel", { repo, revision }),
  configYaml: (ref: string) =>
    call<{ id: string; name: string; content: string; fitted: boolean }>("GET", `/api/configs/${encodeURIComponent(ref)}/yaml`),
  putConfigYaml: (ref: string, content: string) =>
    call<unknown>("PUT", `/api/configs/${encodeURIComponent(ref)}/yaml`, { content }),
  learned: (model: string) =>
    call<Learned>("GET", `/api/learned?model=${encodeURIComponent(model)}`),
  forgetLearned: (model: string, what: { key?: string; kind?: "backend" } = {}) =>
    call<Learned>("DELETE", `/api/learned?${new URLSearchParams({ model, ...what })}`),
  updates: () => call<Updates>("GET", "/api/updates"),
  checkUpdates: () => call<Updates>("POST", "/api/updates/check"),
  reviewUpdate: (key: string) => call<UpdateReview>("GET", `/api/updates/review?${new URLSearchParams({ key })}`),
  updateText: (key: string, path: string, side: "old" | "new") =>
    call<{ text: string | null; why?: string }>("GET", `/api/updates/text?${new URLSearchParams({ key, path, side })}`),
  approveUpdate: (key: string, commit = "") =>
    call<{ key: string; commit?: string; downloading?: string }>("POST", "/api/updates/approve", { key, commit }),
  clearIncomplete: (kind: string, repo: string) =>
    call<{ freed: number }>("POST", "/api/storage/incomplete", { kind, repo }),
  hfToken: () => call<{ set: boolean; from: "settings" | "environment" | null; hint: string | null }>("GET", "/api/settings/hf-token"),
  putHfToken: (token: string | null) =>
    call<{ set: boolean; from: "settings" | "environment" | null; hint: string | null; user?: string; check?: string }>(
      "PUT", "/api/settings/hf-token", { token }),
  pauseDownload: (repo: string, revision: string) =>
    call<unknown>("POST", "/api/downloads/pause", { repo, revision }),
  me: async (): Promise<Me> => {
    // A 401 here is an answer -- nobody is logged in -- not an error.
    const r = await fetch("/api/auth/me");
    return r.json();
  },
  login: (name: string, password: string) => call<{ user: User }>("POST", "/api/auth/login", { name, password }),
  logout: () => call<unknown>("POST", "/api/auth/logout"),
  users: () => call<User[]>("GET", "/api/users"),
  addUser: (name: string, password: string) => call<User>("POST", "/api/users", { name, password }),
  setPassword: (ref: string, password: string) =>
    call<User>("PATCH", `/api/users/${encodeURIComponent(ref)}`, { password }),
  deleteUser: (ref: string) => call<void>("DELETE", `/api/users/${encodeURIComponent(ref)}`),
  keys: () => call<ApiKey[]>("GET", "/api/keys"),
  addKey: (body: { name: string; scope?: "serve" | "manage"; models?: string[] | null; extras?: string[] }) =>
    call<ApiKey & { secret: string }>("POST", "/api/keys", body),
  editKey: (id: string, body: { name?: string; enabled?: boolean; models?: string[] | null; extras?: string[] }) =>
    call<ApiKey>("PATCH", `/api/keys/${encodeURIComponent(id)}`, body),
  resetKey: (id: string) => call<ApiKey & { secret: string }>("POST", `/api/keys/${encodeURIComponent(id)}/reset`),
  deleteKey: (id: string) => call<void>("DELETE", `/api/keys/${encodeURIComponent(id)}`),
  settings: () => call<Settings>("GET", "/api/settings"),
  setSettings: (body: Partial<Settings>) => call<Settings>("PATCH", "/api/settings", body),
  defaultStatus: () => call<{ intent: string | null; why: string | null }>("GET", "/api/settings/default"),
  /** The priorities a new intent starts with, as the manager has them now. */
  defaultPriorities: () => call<PriorityItem[]>("GET", "/api/priorities/default"),
  /** Each slot's fit chosen from again by another list, no start (an edit not saved). */
  previewFits: (intent: string, body: { priorities: unknown[]; floor_context: number | null }) =>
    call<FitPreview[]>("POST", `/api/intents/${encodeURIComponent(intent)}/fits/preview`, body),
  fit: (intent: string, slot: string | null,
        options: { exclude_slots?: string[]; limit?: number | null; confirms?: number | null } = {}) =>
    call<unknown>("POST", `/api/intents/${encodeURIComponent(intent)}/fit`, { slot, ...options }),
};
