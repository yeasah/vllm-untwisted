// The modes an intent exposes (`handle:mode`): an adapter, a chat template, sampling
// defaults, bundled under a name. A mode with a LoRA says its rank -- read ahead from the
// adapter's config, before anything is downloaded -- and, once any are chosen, what the
// adapters cost: vLLM reserves buffers for the largest rank, rounded up to a size it takes,
// for each adapter one batch may mix (`adapters.buffer_elements`).
import type { CatalogueEntry, Loras } from "../api/client";

export function loraBytes(loras: Loras, rank: number, batch: number): number | null {
  const per = loras.bytes_per_rank;
  if (!per) return null;
  return batch * bucket(loras.ranks, rank) * Object.values(per).reduce((a, b) => a + b, 0);
}

/** The `max_lora_rank` vLLM takes that holds `rank`. */
export function bucket(ranks: number[], rank: number): number {
  return ranks.find((r) => r >= rank) ?? rank;
}

const gib = (b: number) => `${(b / 2 ** 30).toFixed(b < 2 ** 30 ? 2 : 1)} GiB`;

export function Modes({ modes, loras, chosen, onChange, refused, batch }: {
  modes: CatalogueEntry[];
  loras: Loras | null;
  chosen: string[];
  onChange: (ids: string[]) => void;
  /** Why no LoRA can be served with the quants chosen, if none can. */
  refused: string | null;
  /** Adapters one batch may mix. */
  batch: number;
}) {
  if (!modes.length) return null;
  const byId = new Map((loras?.loras ?? []).map((l) => [l.id, l]));
  const lora = (m: CatalogueEntry) => (m.lora ? byId.get(String(m.lora)) : undefined);
  const ranks = chosen.map((id) => modes.find((m) => m.id === id)).filter((m) => m?.lora)
    .map((m) => lora(m!)?.rank).filter((r): r is number => r != null);
  const top = ranks.length ? Math.max(...ranks) : null;
  const cost = top != null && loras ? loraBytes(loras, top, batch) : null;
  return (
    <div className="modes">
      <p className="quiet">
        Modes, if wanted: each a way of using the model -- an adapter, a chat template, sampling
        defaults -- that a client asks for as <code>handle:mode</code>. The plain handle stays the
        model as it is.
      </p>
      {modes.map((m) => {
        const l = lora(m);
        const blocked = !!m.lora && !!refused;
        return (
          <label key={m.id} className="check mode" title={blocked ? refused! : undefined}>
            <input type="checkbox" checked={chosen.includes(m.id)} disabled={blocked}
                   onChange={(e) => onChange(e.target.checked ? [...chosen, m.id]
                                                              : chosen.filter((x) => x !== m.id))} />
            <b>{m.name}</b>
            {m.description && <span className="quiet"> -- {m.description}</span>}
            {m.lora && (
              <span className="quiet">
                {" "}· LoRA {l?.name ?? ""}{l?.rank != null ? `, rank ${l.rank}` : l?.error ? " (rank unknown)" : ""}
                {l && !l.downloaded ? ", not downloaded" : ""}
              </span>
            )}
          </label>
        );
      })}
      {refused && modes.some((m) => m.lora) && <p className="warn">{refused}.</p>}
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
