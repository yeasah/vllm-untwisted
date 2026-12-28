import { k } from "../names";
import type { PriorityItem } from "./PriorityList";

/** Past this many sequences, vLLM is started in throughput mode (`render.THROUGHPUT_PAST`). */
const THROUGHPUT_PAST = 4;
const SEQUENCES = [1, 2, 4, 8, 16, 32];

interface Target { sequences: number; kv_reserve?: number }

/** A concurrency item: requests at once, on a ladder, then the KV they share in contexts'
 * worth -- and what that comes to at the context the list reaches for before it. */
export function ConcurrencyEditor({ item, onChange, context }: {
  item: PriorityItem;
  onChange: (p: PriorityItem) => void;
  /** The context the list asks for by this item, for the arithmetic; null for none. */
  context: number | null;
}) {
  const t = item.target as Target;
  const s = t.sequences, r = t.kv_reserve ?? 1;
  const set = (next: Target) => onChange({ ...item, target: {
    sequences: next.sequences, kv_reserve: Math.min(Math.max(next.kv_reserve ?? 1, 1), next.sequences) } });
  const reserves = [...new Set([1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32].filter((x) => x <= s).concat([s]))]
    .sort((a, b) => a - b);
  return (
    <div className="concurrencyeditor">
      <p className="quiet">Requests at once first, then the KV they share: an item met as far as the
        slot holds, more requests before more KV.</p>
      <div className="row rungs">
        <span>At once:</span>
        {SEQUENCES.map((n) => (
          <button key={n} className={n === s ? "on" : ""} aria-pressed={n === s}
                  onClick={() => set({ sequences: n, kv_reserve: Math.min(r, n) })}>{n}</button>
        ))}
        <input aria-label="sequences" type="number" min={1} value={s}
               onChange={(e) => {
                 const v = Math.max(1, Math.round(Number(e.target.value) || 1));
                 set({ sequences: v, kv_reserve: Math.min(r, v) });
               }} />
      </div>
      <div className="row rungs">
        <span>Sharing KV for:</span>
        {reserves.map((x) => (
          <button key={x} className={Math.abs(x - r) < 1e-9 ? "on" : ""} aria-pressed={Math.abs(x - r) < 1e-9}
                  onClick={() => set({ sequences: s, kv_reserve: x })}>{x}×</button>
        ))}
        <input aria-label="KV reserve" type="number" min={1} max={s} step={0.5} value={r}
               onChange={(e) => {
                 const v = Number(e.target.value);
                 if (Number.isFinite(v) && v >= 1 && v <= s) set({ sequences: s, kv_reserve: v });
               }} /> contexts
      </div>
      <p>{said(s, r, context)}</p>
      {s > THROUGHPUT_PAST && (
        <p className="quiet">Past {THROUGHPUT_PAST} at once, vLLM is started in throughput mode.</p>
      )}
    </div>
  );
}

/** The arithmetic, in words. */
export function said(s: number, r: number, context: number | null): string {
  if (s === 1) return "One request at a time, with the whole KV to itself.";
  const whole = r >= s ? `every one of the ${s} may use the whole context at once`
    : `${Math.floor(r) === r ? r : r.toFixed(1)} may use the whole context at once, all ${s} if each keeps to ${Math.round((100 * r) / s)}% of it`;
  if (!context) return `${s} at once, KV for ${r}× the context: ${whole}.`;
  return `${s} at once, KV for ${k(Math.ceil(context * r))} tokens (${r}× ${k(context)}): ${whole}`
    + (r < s ? ` -- ${k(Math.floor((context * r) / s))} each.` : ".");
}
