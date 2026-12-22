// The modes an intent exposes (`handle:mode`), laid out as the Model pane is: a list on the
// left saying what each mode is made of -- an adapter, a chat template, sampling defaults,
// or a bundle of them -- and the one in focus on the right: a LoRA's card or a template's,
// the sampling values themselves, its description. A mode with a LoRA says its rank -- read
// ahead from the adapter's config, before anything is downloaded -- and, once any are chosen,
// what the adapters cost: vLLM reserves buffers for the largest rank, rounded up to a size it
// takes, for each adapter one batch may mix (`adapters.buffer_elements`).
//
// Below the catalogue's own modes, every LoRA the hub index lists for the model, to browse by
// popularity and category (docs/design/catalogue.md, "LoRAs come from an index of the hub").
// One chosen there is named `hub:<org>/<repo>` until the intent is saved or surveyed, which
// makes it a mode; one some intent already chose is that mode.
//
// Every adapter and template here is someone else's work, and says so where it is chosen: an
// adapter can change what the model does in any way at all, and a template is a program run
// on every request. An adapter's own template is never run for choosing the adapter; it is
// a choice of its own, made beside a comparison with the base model's.
import { useMemo, useState } from "react";
import { api, HUB, type CatalogueEntry, type HubLora, type HubLoras, type Loras } from "../api/client";
import { ModelCard } from "../components/ModelCard";
import { TemplateDiff } from "../components/TemplateDiff";

export function loraBytes(loras: Loras, rank: number, batch: number, family = "",
                          embed = false): number | null {
  const per = loras.bytes_per_rank;
  if (!per) return null;
  // Buffers a family's LoRA never allocates (EXL3's routed experts) cost nothing -- nor,
  // on vLLM 0.35, the embedding's and the head's, unless an adapter adapts them.
  const declined = [...(loras.declined?.[family] ?? []),
                    ...(loras.embedding_on_demand && !embed ? ["embedding_head"] : [])];
  const total = Object.entries(per).filter(([k]) => !declined.includes(k)).reduce((a, [, v]) => a + v, 0);
  return batch * bucket(loras.ranks, rank) * total;
}

/** The `max_lora_rank` vLLM takes that holds `rank`. */
export function bucket(ranks: number[], rank: number): number {
  return ranks.find((r) => r >= rank) ?? rank;
}

const gib = (b: number) => `${(b / 2 ** 30).toFixed(b < 2 ** 30 ? 2 : 1)} GiB`;

/** Sampling values as the catalogue states them, in the order a person reads them. */
const SAMPLING = ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
                  "repetition_penalty", "max_tokens"];

/** A day counted from the Unix epoch, as a date. */
const date = (d: number | null) => (d == null ? "?" : new Date(d * 864e5).toISOString().slice(0, 10));

/** What a browsed LoRA is chosen as: the mode it already is, or the reference that makes it. */
export const hubRef = (l: HubLora) => l.mode ?? HUB + l.repo;

/** What choosing a LoRA trusts its publisher with. */
function LoraCaution({ hub }: { hub?: boolean }) {
  return (
    <div className="caution">
      <p>
        <b>A LoRA can change what the model does in any way at all</b> -- what it says, what it
        refuses, what it does with tools -- and nothing about it can be read to find out. A
        change can be subtle, or wait for a particular prompt. Using one trusts its publisher
        about as far as the base model's.
      </p>
      {hub && <p>Adapters here are listed as a scan of the hub found them: nobody has reviewed them.</p>}
    </div>
  );
}

/** What running a template trusts its author with. */
function TemplateCaution({ who }: { who: string }) {
  return (
    <div className="caution">
      <p>
        <b>A chat template is a program</b>, from {who}, run on every request: it decides exactly
        what the model is shown. It can add instructions nobody sees, drop or rewrite what is
        sent, and change how tools are called. Running it trusts {who} with that.
      </p>
    </div>
  );
}

/** Whether a browsed LoRA's mode runs the template its adapter brings: off unless chosen,
 * with what it changes from the base model's beside the choice. */
function HubTemplate({ l, model, onChange }: { l: HubLora; model: string; onChange: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const set = (on: boolean) => {
    setBusy(true);
    setError(null);
    api.hubTemplate(model, l.repo, on).then(onChange).catch((e) => setError(String(e?.message ?? e)))
      .finally(() => setBusy(false));
  };
  return (
    <>
      <p className="quiet">
        It brings a chat template of its own, which may be what it was trained with.
        {l.template_applied ? " Its mode runs it." : " Its mode does not run it unless that is chosen here; without it, the base model's is used."}
      </p>
      <TemplateCaution who={`the adapter's publisher (${l.repo.split("/")[0]})`} />
      <label className="check">
        <input type="checkbox" checked={l.template_applied} disabled={busy}
               onChange={(e) => set(e.target.checked)} />
        Run this adapter's chat template
      </label>
      {error && <p className="error">{error}</p>}
      <TemplateDiff key={l.repo} model={model} of={{ repo: l.repo }} />
    </>
  );
}

export function Modes({ modes, entries, loras, hub, chosen, onChange, family, moe, batch, model, onHubChange }: {
  modes: CatalogueEntry[];
  /** The model's catalogue entries a mode names, by kind. */
  entries: { lora?: CatalogueEntry[]; chat_template?: CatalogueEntry[]; sampling?: CatalogueEntry[] };
  loras: Loras | null;
  /** The hub index's LoRAs for the model, if there is an index to be had. */
  hub: HubLoras | null;
  chosen: string[];
  onChange: (ids: string[]) => void;
  /** The quant family the intent's quants are in, and whether the model is an MoE: what
   * decides whether a LoRA can be served at all. */
  family: string;
  moe: boolean;
  /** Adapters one batch may mix. */
  batch: number;
  /** The base model, by name: what a template is compared with, and a hub mode made under. */
  model: string;
  /** The hub's list has changed here (a template run or let go), and is to be read again. */
  onHubChange: () => void;
}) {
  const [focus, setFocus] = useState<string | null>(null);
  const browsed = hub?.loras ?? [];
  // One list at a time: the modes, or the hub's -- each a pane's height, and two in one
  // scrolling pane scrolled every way at once (as the user found it, 2026-12-11).
  const [source, setSource] = useState<"modes" | "hub" | null>(null);
  // The catalogue's own first; a mode made from the hub is listed with them once chosen.
  const listed = modes.filter((m) => m.origin !== "hub" || chosen.includes(m.id));
  if (!listed.length && !browsed.length) return null;
  const find = (kind: keyof typeof entries, id: unknown) =>
    (entries[kind] ?? []).find((e) => e.id === id);
  const byId = new Map((loras?.loras ?? []).map((l) => [l.id, l]));
  const lora = (m: CatalogueEntry) => (m.lora ? byId.get(String(m.lora)) : undefined);
  /** Why a mode cannot be served here, if it cannot. */
  const refused = (m: CatalogueEntry): string | null => {
    if (!m.lora || !loras) return null;
    const own = lora(m)?.refused;
    return own?.all ?? (moe ? loras.refused[family] ?? own?.[family] ?? null : null);
  };
  const hubWhy = (l: HubLora) => l.refused.all ?? l.refused[family] ?? null;
  const isChosen = (l: HubLora) => chosen.includes(HUB + l.repo) || (!!l.mode && chosen.includes(l.mode));
  const toggleHub = (l: HubLora, on: boolean) => {
    const rest = chosen.filter((x) => x !== HUB + l.repo && x !== l.mode);
    onChange(on ? [...rest, hubRef(l)] : rest);
  };
  const ranks = chosen.map((id) => {
    const m = modes.find((x) => x.id === id);
    if (m?.lora) return lora(m)?.rank;
    return browsed.find((l) => hubRef(l) === id || HUB + l.repo === id)?.rank;
  }).filter((r): r is number => r != null);
  const top = ranks.length ? Math.max(...ranks) : null;
  const embed = chosen.some((id) => {
    const m = modes.find((x) => x.id === id);
    if (m?.lora) return !!lora(m)?.embed;
    return !!browsed.find((l) => hubRef(l) === id || HUB + l.repo === id)?.embed;
  });
  const cost = top != null && loras ? loraBytes(loras, top, batch, family, embed) : null;
  const focusHub = focus?.startsWith(HUB) ? browsed.find((l) => HUB + l.repo === focus) : undefined;
  // On the hub's tab, only what was looked at there: not a mode left from the other.
  const onHub = !!hub && (source ?? (listed.length || !hub ? "modes" : "hub")) === "hub";
  const shown = focusHub || onHub ? undefined
    : listed.find((m) => m.id === focus) ?? listed.find((m) => chosen.includes(m.id)) ?? listed[0];
  // Browsed LoRAs chosen but not yet modes here, shown with the chosen ones above the list.
  const picked = browsed.filter((l) => isChosen(l) && !listed.some((m) => m.id === l.mode));
  const tab = source ?? (listed.length || picked.length || !hub ? "modes" : "hub");

  const parts = (m: CatalogueEntry) => [
    m.lora ? `LoRA${lora(m)?.rank != null ? ` r${lora(m)!.rank}` : ""}` : null,
    m.chat_template ? "chat template" : null,
    m.sampling ? "sampling" : null,
    m.default_reasoning ? `reasoning ${m.default_reasoning}` : null,
  ].filter((x): x is string => !!x);

  return (
    <div className="modes">
      <p className="quiet">
        Modes, if wanted: each a way of using the model -- an adapter, a chat template, sampling
        defaults, or a bundle of them -- that a client asks for as <code>handle:mode</code>. The
        plain handle stays the model as it is.
      </p>
      <div className="modelpane">
        <div className="modecolumn">
        {hub && (
          <div className="tabs row sourcetabs">
            {/* The detail beside is the tab's: what was looked at in the other is let go. */}
            <button className={tab === "modes" ? "on" : ""} onClick={() => { setSource("modes"); setFocus(null); }}>
              Modes ({listed.length + picked.length})</button>
            <button className={tab === "hub" ? "on" : ""} onClick={() => { setSource("hub"); setFocus(null); }}>
              From the hub ({browsed.length})</button>
          </div>
        )}
        {tab === "modes" && !listed.length && !picked.length && (
          <p className="quiet">None yet: choose from the hub's.</p>
        )}
        {tab === "modes" && <ul className="modellist">
          {listed.map((m) => {
            const why = refused(m);
            return (
              <li key={m.id}>
                <div className={`modeitem ${m.id === shown?.id ? "on" : ""}`} onClick={() => setFocus(m.id)}>
                  <label className="check mode" title={why ?? undefined}>
                    <input type="checkbox" checked={chosen.includes(m.id)} disabled={!!why}
                           onChange={(e) => onChange(e.target.checked ? [...chosen, m.id]
                                                                      : chosen.filter((x) => x !== m.id))} />
                    <b>{m.name}</b>
                  </label>
                  <span className="badges">
                    {parts(m).map((p) => <i key={p}>{p}</i>)}
                    {lora(m) && !lora(m)!.downloaded && <i>not downloaded</i>}
                    {lora(m)?.note && <i title={lora(m)!.note}>no prompt logprobs</i>}
                    {why && <i className="refused">cannot serve here</i>}
                  </span>
                </div>
              </li>
            );
          })}
          {picked.map((l) => (
            <li key={l.repo}>
              <HubItem l={l} on={focus === HUB + l.repo} checked why={hubWhy(l)}
                       onFocus={() => setFocus(HUB + l.repo)} onCheck={(v) => toggleHub(l, v)} />
            </li>
          ))}
        </ul>}
        {hub && tab === "hub" && <Browse hub={hub} focus={focus} setFocus={setFocus} isChosen={isChosen}
                                         toggle={toggleHub} why={hubWhy} />}
        </div>
        <div className="modeldetail sticky">
          {focusHub ? <HubDetail l={focusHub} why={hubWhy(focusHub)} model={model} onHubChange={onHubChange} />
            : shown && <ModeDetail mode={shown} find={find} lora={lora(shown)} refused={refused(shown)} model={model}
                                   hub={shown.origin === "hub" ? browsed.find((l) => l.mode === shown.id) : undefined}
                                   onHubChange={onHubChange} />}
        </div>
      </div>
      {top != null && (
        <p className="note">
          Largest rank {top}{loras && bucket(loras.ranks, top) !== top
            ? `, so vLLM reserves rank ${bucket(loras.ranks, top)}` : ""}.
          {cost != null && ` LoRA buffers take about ${gib(cost)} of VRAM`
            + (batch > 1 ? ` for ${batch} adapters in one batch` : "")
            + ` -- every layer LoRA can apply to, whatever the adapters target. A survey measures it.`}
        </p>
      )}
    </div>
  );
}

function ModeDetail({ mode, find, lora, refused, model, hub, onHubChange }: {
  mode: CatalogueEntry;
  find: (kind: "lora" | "chat_template" | "sampling", id: unknown) => CatalogueEntry | undefined;
  lora?: Loras["loras"][number];
  refused: string | null;
  model: string;
  /** For a mode made from the hub index, the LoRA it was made from. */
  hub?: HubLora;
  onHubChange: () => void;
}) {
  const adapter = mode.lora ? find("lora", mode.lora) : undefined;
  const template = mode.chat_template ? find("chat_template", mode.chat_template) : undefined;
  const sampling = mode.sampling ? find("sampling", mode.sampling) : undefined;
  // A part's description is the part's: shown with it, never as the whole mode's.
  return (
    <>
      <h3>{mode.name}</h3>
      {mode.description && <p>{mode.description}</p>}
      {refused && <p className="warn">Not with these quants: {refused}.</p>}
      {mode.default_reasoning ? <p className="quiet">Reasoning: {String(mode.default_reasoning)} unless the client asks otherwise.</p> : null}
      {sampling && (
        <>
          <p className="quiet">Sampling defaults{mode.implicit ? "" : ` (${sampling.name})`}, which a client's own settings override:</p>
          {sampling.description && <p>{sampling.description}</p>}
          <table className="params">
            <tbody>
              {SAMPLING.filter((k) => sampling[k] != null).map((k) => (
                <tr key={k}><th>{k.replace(/_/g, " ")}</th><td>{String(sampling[k])}</td></tr>
              ))}
            </tbody>
          </table>
        </>
      )}
      {adapter && (
        <>
          <p className="quiet">
            A LoRA adapter{mode.implicit ? "" : ` (${adapter.name})`}{lora?.rank != null ? ` of rank ${lora.rank}` : ""}
            {lora && !lora.downloaded ? ", not downloaded yet" : ""}.
            {template && adapter.standalone === false ? " Trained with the template below, and only right with it." : ""}
          </p>
          {adapter.description && <p>{adapter.description}</p>}
          <LoraCaution hub={mode.origin === "hub"} />
          {hub?.template === "own" && <HubTemplate l={hub} model={model} onChange={onHubChange} />}
          {typeof adapter.repo === "string" && <ModelCard repo={adapter.repo} />}
        </>
      )}
      {template && !(hub?.template === "own") && (
        <>
          <p className="quiet">
            A chat template{mode.implicit ? "" : ` (${template.name})`}
            {template.type === "vllm" ? `, from vLLM's own (${String(template.path)})` : ""}: how
            the conversation is laid out for the model, in place of the base model's own.
          </p>
          {template.description && <p>{template.description}</p>}
          {template.type === "hf_repo" && typeof template.repo === "string" && (
            <TemplateCaution who={`its publisher (${template.repo.split("/")[0]})`} />
          )}
          <TemplateDiff key={String(mode.chat_template)} model={model} of={{ entry: String(mode.chat_template) }} />
          {template.type === "hf_repo" && typeof template.repo === "string" && !adapter && <ModelCard repo={template.repo} />}
        </>
      )}
    </>
  );
}

/** How the hub's LoRAs can be ordered: by what the hub counts, or by when. */
const SORTS: Record<string, { label: string; key: (l: HubLora) => number }> = {
  trending: { label: "trending", key: (l) => l.trending ?? 0 },
  likes: { label: "likes", key: (l) => l.likes ?? 0 },
  downloads: { label: "downloads (30 days)", key: (l) => l.downloads ?? 0 },
  created: { label: "newest", key: (l) => l.created ?? 0 },
  modified: { label: "recently updated", key: (l) => l.modified ?? 0 },
};

/** How many of the list are shown before asking for more. */
const PAGE = 40;

function Browse({ hub, focus, setFocus, isChosen, toggle, why }: {
  hub: HubLoras;
  focus: string | null;
  setFocus: (f: string) => void;
  isChosen: (l: HubLora) => boolean;
  toggle: (l: HubLora, on: boolean) => void;
  why: (l: HubLora) => string | null;
}) {
  const [sort, setSort] = useState("trending");
  const [category, setCategory] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [servable, setServable] = useState(true);
  const [count, setCount] = useState(PAGE);
  const categories = useMemo(() => {
    const n = new Map<string, number>();
    for (const l of hub.loras) n.set(l.category ?? "other", (n.get(l.category ?? "other") ?? 0) + 1);
    return [...n.entries()].sort((a, b) => b[1] - a[1]);
  }, [hub]);
  const words = text.toLowerCase().split(/\s+/).filter(Boolean);
  const found = hub.loras
    .filter((l) => !category || (l.category ?? "other") === category)
    .filter((l) => !servable || !why(l))
    .filter((l) => words.every((w) => l.repo.toLowerCase().includes(w)))
    .sort((a, b) => SORTS[sort].key(b) - SORTS[sort].key(a) || a.repo.localeCompare(b.repo));
  if (!hub.available) {
    return <p className="quiet">No LoRAs from the hub index: {hub.why}.</p>;
  }
  return (
    <div className="browse">
      <p className="quiet">
        Every adapter published for this model, as a scan of the hub found them -- {hub.loras.length} of
        them, unreviewed. Choosing one makes it a mode when the intent is kept.
        {hub.stale ? ` The hub could not be asked just now (${hub.stale}), so this is the list as last read.` : ""}
      </p>
      <p className="warn">
        Anyone can publish an adapter, and one can change what the model does in any way: choosing
        one trusts whoever published it. Popularity is not review.
      </p>
      <div className="row browsecontrols">
        <label>Order by
          <select value={sort} onChange={(e) => setSort(e.target.value)}>
            {Object.entries(SORTS).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
          </select>
        </label>
        <label>Search
          <input value={text} onChange={(e) => { setText(e.target.value); setCount(PAGE); }}
                 placeholder="repo or org" />
        </label>
        <label className="check">
          <input type="checkbox" checked={servable} onChange={(e) => setServable(e.target.checked)} />
          only what can be served here
        </label>
      </div>
      <div className="chips">
        <button className={category == null ? "on" : ""} onClick={() => { setCategory(null); setCount(PAGE); }}>
          all {hub.loras.length}
        </button>
        {categories.map(([c, n]) => (
          <button key={c} className={category === c ? "on" : ""} onClick={() => { setCategory(c); setCount(PAGE); }}>
            {c} {n}
          </button>
        ))}
      </div>
      <ul className="modellist browselist">
        {found.slice(0, count).map((l) => (
          <li key={l.repo}>
            <HubItem l={l} on={focus === HUB + l.repo} checked={isChosen(l)} why={why(l)} repo
                     onFocus={() => setFocus(HUB + l.repo)} onCheck={(v) => toggle(l, v)} />
          </li>
        ))}
      </ul>
      {found.length > count && (
        <button onClick={() => setCount(count + PAGE)}>{found.length - count} more</button>
      )}
      {!found.length && <p className="quiet">Nothing here matches.</p>}
    </div>
  );
}

function HubItem({ l, on, checked, why, repo, onFocus, onCheck }: {
  l: HubLora; on: boolean; checked: boolean; why: string | null; repo?: boolean;
  onFocus: () => void; onCheck: (v: boolean) => void;
}) {
  // Only the box chooses: in a long list of strangers, looking at one must not take it.
  return (
    <div className={`modeitem ${on ? "on" : ""}`} onClick={onFocus}>
      <span className="check mode" title={why ?? undefined}>
        <input type="checkbox" checked={checked} disabled={!!why && !checked} aria-label={`use ${l.name}`}
               onClick={(e) => e.stopPropagation()} onChange={(e) => onCheck(e.target.checked)} />
        <b>{l.name}</b>
        {repo && <span className="quiet"> {l.repo.split("/")[0]}</span>}
      </span>
      <span className="badges">
        {l.category && <i>{l.category}</i>}
        {l.rank != null && <i>LoRA r{l.rank}</i>}
        {l.template === "own" && <i title={l.template_applied ? "its mode runs the template it brings"
                                              : "it brings a template, which its mode does not run unless chosen"}>
          {l.template_applied ? "own chat template, run" : "own chat template"}</i>}
        <i>{l.likes ?? 0} likes</i>
        <i title="downloads in the last 30 days">{l.downloads ?? 0} dl</i>
        <i title="last updated">{date(l.modified)}</i>
        {why && <i className="refused">cannot serve here</i>}
      </span>
    </div>
  );
}

function HubDetail({ l, why, model, onHubChange }: {
  l: HubLora; why: string | null; model: string; onHubChange: () => void;
}) {
  const dir = l.path?.includes("/") ? l.path.slice(0, l.path.lastIndexOf("/")) : null;
  return (
    <>
      <h3>{l.name}</h3>
      <p className="quiet">
        <code>{l.repo}</code>, from the hub index: created {date(l.created)}, updated {date(l.modified)};
        {" "}{l.likes ?? 0} likes, {l.downloads ?? 0} downloads in the last 30 days.
      </p>
      {why && <p className="warn">Not with these quants: {why}.</p>}
      <p className="quiet">
        A LoRA adapter{l.rank != null ? ` of rank ${l.rank}` : ""}{dir ? `, the one at ${dir}/ in its repo` : ""}.
        {l.template === "base" ? " The chat template it ships is a copy of the base model's, so it is left out." : ""}
        {l.routed_experts ? " Its config names routed experts among what it adapts." : ""}
      </p>
      <LoraCaution hub />
      {l.template === "own" && <HubTemplate l={l} model={model} onChange={onHubChange} />}
      <ModelCard repo={l.repo} />
    </>
  );
}
