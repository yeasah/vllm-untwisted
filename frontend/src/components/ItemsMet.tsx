import type { ItemMet } from "../api/client";
import { itemSaid, type PriorityItem } from "./PriorityList";

/** Each priority against what the fit kept, in the list's order: met, short and by how
 * much, or -- for the best possible, or a figure not known -- only what it came to. */
export function ItemsMet({ items }: { items: ItemMet[] }) {
  return (
    <ol className="itemsmet">
      {items.map((m) => (
        <li key={m.n} className={m.met === false ? "short" : m.met ? "met" : "even"}
            title={m.estimated ? "estimated by the decode model, not timed" : undefined}>
          <span className="mark" aria-hidden>{m.met === false ? "✗" : m.met ? "✓" : "·"}</span>
          {itemSaid(m.item as PriorityItem)}: <b>{m.achieved_said}</b>
          {m.met === false && <span className="quiet"> -- short</span>}
        </li>
      ))}
    </ol>
  );
}
