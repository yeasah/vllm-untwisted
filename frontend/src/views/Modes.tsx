// The modes an intent exposes (`handle:mode`), laid out as the Model pane is: a list on the
// left saying what each mode is made of -- an adapter, a chat template, sampling defaults,
// or a bundle of them -- and the one in focus on the right: a LoRA's card or a template's,
// the sampling values themselves, its description. A mode with a LoRA says its rank -- read
// ahead from the adapter's config, before anything is downloaded -- and, once any are chosen,
// what the adapters cost: vLLM reserves buffers for the largest rank, rounded up to a size it
// takes, for each adapter one batch may mix (`adapters.buffer_elements`).
import { useState } from "react";
import type { CatalogueEntry, Loras } from "../api/client";
import { ModelCard } from "../components/ModelCard";

export function loraBytes(loras: Loras, rank: number, batch: number, family = ""): number | null {
  const per = loras.bytes_per_rank;
  if (!per) return null;
  // Buffers a family's LoRA never allocates (EXL3's routed experts) cost nothing.
  const declined = loras.declined?.[family] ?? [];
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

export function Modes({ modes, entries, loras, chosen, onChange, family, moe, batch }: {
  modes: CatalogueEntry[];
  /** The model's catalogue entries a mode names, by kind. */
  entries: { lora?: CatalogueEntry[]; chat_template?: CatalogueEntry[]; sampling?: CatalogueEntry[] };
  loras: Loras | null;
  chosen: string[];
  onChange: (ids: string[]) => void;
  /** The quant family the intent's quants are in, and whether the model is an MoE: what
   * decides whether a LoRA can be served at all. */
  family: string;
  moe: boolean;
  /** Adapters one batch may mix. */
  batch: number;
}) {
  const [focus, setFocus] = useState<string | null>(null);
  if (!modes.length) return null;
  const find = (kind: keyof typeof entries, id: unknown) =>
    (entries[kind] ?? []).find((e) => e.id === id);
  const byId = new Map((loras?.loras ?? []).map((l) => [l.id, l]));
  const lora = (m: CatalogueEntry) => (m.lora ? byId.get(String(m.lora)) : undefined);
  /** Why a mode cannot be served here, if it cannot. */
  const refused = (m: CatalogueEntry): string | null => {
    if (!m.lora || !moe || !loras) return null;
    return loras.refused[family] ?? lora(m)?.refused?.[family] ?? null;
  };
  const ranks = chosen.map((id) => modes.find((m) => m.id === id)).filter((m) => m?.lora)
    .map((m) => lora(m!)?.rank).filter((r): r is number => r != null);
  const top = ranks.length ? Math.max(...ranks) : null;
  const cost = top != null && loras ? loraBytes(loras, top, batch, family) : null;
  const shown = modes.find((m) => m.id === focus) ?? modes.find((m) => chosen.includes(m.id)) ?? modes[0];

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
        <ul className="modellist">
          {modes.map((m) => {
            const why = refused(m);
            return (
              <li key={m.id}>
                <div className={`modeitem ${m.id === shown.id ? "on" : ""}`} onClick={() => setFocus(m.id)}>
                  <label className="check mode" title={why ?? undefined}>
                    <input type="checkbox" checked={chosen.includes(m.id)} disabled={!!why}
                           onChange={(e) => onChange(e.target.checked ? [...chosen, m.id]
                                                                      : chosen.filter((x) => x !== m.id))} />
                    <b>{m.name}</b>
                  </label>
                  <span className="badges">
                    {parts(m).map((p) => <i key={p}>{p}</i>)}
                    {lora(m) && !lora(m)!.downloaded && <i>not downloaded</i>}
                    {why && <i className="refused">cannot serve here</i>}
                  </span>
                </div>
              </li>
            );
          })}
        </ul>
        <div className="modeldetail">
          <ModeDetail mode={shown} find={find} lora={lora(shown)} refused={refused(shown)} />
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

function ModeDetail({ mode, find, lora, refused }: {
  mode: CatalogueEntry;
  find: (kind: "lora" | "chat_template" | "sampling", id: unknown) => CatalogueEntry | undefined;
  lora?: Loras["loras"][number];
  refused: string | null;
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
          {typeof adapter.repo === "string" && <ModelCard repo={adapter.repo} />}
        </>
      )}
      {template && (
        <>
          <p className="quiet">
            A chat template{mode.implicit ? "" : ` (${template.name})`}
            {template.type === "vllm" ? `, from vLLM's own (${String(template.path)})` : ""}: how
            the conversation is laid out for the model.
          </p>
          {template.description && <p>{template.description}</p>}
          {template.type === "hf_repo" && typeof template.repo === "string" && !adapter && <ModelCard repo={template.repo} />}
        </>
      )}
    </>
  );
}
