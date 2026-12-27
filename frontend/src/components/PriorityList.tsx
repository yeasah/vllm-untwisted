import { useState } from "react";

/** One item of an intent's priorities (`vllm_untwisted/priorities.py`): an attribute and a
 * target, or the best possible. */
export interface PriorityItem {
  attribute: Attribute;
  target?: unknown;
  best?: boolean;
  measure?: string;
}
export type Attribute = "context" | "quality" | "performance" | "concurrency" | "kv_precision";

export const ATTRIBUTE_LABELS: Record<Attribute, string> = {
  context: "context", quality: "quality", performance: "performance",
  concurrency: "concurrency", kv_precision: "KV precision",
};
const ATTRIBUTES = Object.keys(ATTRIBUTE_LABELS) as Attribute[];
/** KV types, most precise first (`requirements.KV_DTYPES`). */
export const KV_LADDER = ["auto", "fp8", "turboquant_4bit_nc", "nvfp4"] as const;
const KV_NAMES: Record<string, string> = {
  auto: "16-bit", fp8: "fp8", turboquant_4bit_nc: "turboquant 4-bit", nvfp4: "nvfp4",
};
/** Quality's measures, and which run lower-is-better. */
export const MEASURES: Record<string, string> = {
  bpw: "bpw", kld: "KLD", retention: "retention", confident_errors: "confident errors",
};
const LOWER_IS_BETTER = ["kld", "confident_errors"];
export const DEFAULT_QUALITY = "default";

/** What a new intent starts with (`priorities.DEFAULT`): any quant, then 32K, the default
 * quality, 70% of base, four at once, fp8 or better, and as much context as is left. */
export const DEFAULT_PRIORITIES: PriorityItem[] = [
  { attribute: "context", target: 32768 },
  { attribute: "quality", target: DEFAULT_QUALITY, measure: "bpw" },
  { attribute: "performance", target: 0.7 },
  { attribute: "concurrency", target: { sequences: 4, kv_reserve: 1 } },
  { attribute: "kv_precision", target: "fp8" },
  { attribute: "context", best: true },
];

/** A fresh item of an attribute, at a sensible target. */
function fresh(attribute: Attribute, contexts: number[]): PriorityItem {
  switch (attribute) {
    case "context": return { attribute, target: contexts[Math.min(2, contexts.length - 1)] ?? 32768 };
    case "quality": return { attribute, target: DEFAULT_QUALITY, measure: "bpw" };
    case "performance": return { attribute, target: 0.7 };
    case "concurrency": return { attribute, target: { sequences: 4, kv_reserve: 1 } };
    case "kv_precision": return { attribute, target: "fp8" };
  }
}

/** An item as said, short. */
export function itemSaid(p: PriorityItem): string {
  const a = ATTRIBUTE_LABELS[p.attribute];
  if (p.best) return `best ${a}`;
  if (p.attribute === "concurrency") {
    const t = p.target as { sequences: number; kv_reserve?: number };
    return `concurrency ${t.sequences} at ${t.kv_reserve ?? 1}x`;
  }
  if (p.attribute === "context") return `context ${Number(p.target) / 1024}K`;
  if (p.attribute === "performance") return `performance ${Math.round(Number(p.target) * 100)}%`;
  if (p.attribute === "kv_precision") return `KV ${KV_NAMES[String(p.target)] ?? p.target}`;
  const measure = MEASURES[p.measure ?? "bpw"] ?? p.measure;
  if (p.target === DEFAULT_QUALITY) return `quality default ${measure}`;
  if (typeof p.target === "object" && p.target) {
    return `quality no worse than ${(p.target as { no_worse_than?: string }).no_worse_than} (${measure})`;
  }
  return `quality ${p.target} ${measure}`;
}

/** Whether a target asks for more than one before it of the same attribute. */
function beyond(p: PriorityItem, before: unknown): boolean {
  const t = p.target;
  if (p.attribute === "kv_precision") {
    return KV_LADDER.indexOf(t as never) < KV_LADDER.indexOf(before as never);
  }
  if (p.attribute === "concurrency") {
    const a = t as { sequences: number; kv_reserve?: number };
    const b = before as { sequences: number; kv_reserve?: number };
    return a.sequences > b.sequences || (a.sequences === b.sequences && (a.kv_reserve ?? 1) > (b.kv_reserve ?? 1));
  }
  if (p.attribute === "quality" && (t === DEFAULT_QUALITY || before === DEFAULT_QUALITY)) return true;
  if (LOWER_IS_BETTER.includes(p.measure ?? "")) return Number(t) < Number(before);
  return Number(t) > Number(before);
}

/** What in a list is harmless and probably not meant (`priorities.lint`): an item that can
 * change nothing, its attribute reached for as far by an item before it. */
export function lint(items: PriorityItem[]): string[] {
  const out: string[] = [];
  const reached = new Map<string, unknown>();
  items.forEach((p, i) => {
    const key = `${p.attribute}:${p.attribute === "quality" ? p.measure ?? "bpw" : ""}`;
    const has = reached.has(key);
    const before = reached.get(key);
    if (has && before === null) {
      out.push(`item ${i + 1} (${itemSaid(p)}) changes nothing: an earlier item already asks for the best ${ATTRIBUTE_LABELS[p.attribute]} possible`);
    } else if (has && !p.best && !beyond(p, before)) {
      out.push(`item ${i + 1} (${itemSaid(p)}) changes nothing: an earlier item already asks for as much`);
    }
    if (!(has && before === null)) {
      reached.set(key, p.best ? null : !has || beyond(p, before) ? p.target : before);
    }
  });
  return out;
}

function k(n: number): string {
  return n >= 1024 * 1024 ? `${n / 1024 / 1024}M` : `${n / 1024}K`;
}

/** An intent's priorities, in order: each an attribute and what to reach for, met top to
 * bottom; dragged by its handle, or moved with its arrows; the last the best possible of
 * something, always. */
export function PriorityList({ items, onChange, contexts, measures = ["bpw"] }: {
  items: PriorityItem[];
  onChange: (items: PriorityItem[]) => void;
  /** The contexts the model takes, for context's selector. */
  contexts: number[];
  /** Quality's measures there are figures for: bpw always, evals' where there are evals. */
  measures?: string[];
}) {
  const [dragging, setDragging] = useState<number | null>(null);
  const last = items.length - 1;
  const set = (i: number, p: PriorityItem) => onChange(items.map((x, j) => (j === i ? p : x)));
  const move = (from: number, to: number) => {
    // The last stays last: it is the best possible of something, always.
    if (from === last || to === last || to < 0 || to >= last) return;
    const next = [...items];
    const [it] = next.splice(from, 1);
    next.splice(to, 0, it);
    onChange(next);
  };
  const warnings = lint(items);

  const editor = (p: PriorityItem, i: number) => {
    switch (p.attribute) {
      case "context":
        return (
          <select aria-label="context" value={Number(p.target)}
                  onChange={(e) => set(i, { ...p, target: Number(e.target.value) })}>
            {contexts.map((c) => <option key={c} value={c}>{k(c)} tokens</option>)}
            {!contexts.includes(Number(p.target)) && <option value={Number(p.target)}>{k(Number(p.target))} tokens</option>}
          </select>
        );
      case "performance":
        return (
          <span>
            <input aria-label="performance" type="number" min={5} max={400} step={5}
                   value={Math.round(Number(p.target) * 100)}
                   onChange={(e) => {
                     const v = Number(e.target.value);
                     if (Number.isFinite(v) && v > 0 && v <= 400) set(i, { ...p, target: v / 100 });
                   }} />% of base
          </span>
        );
      case "kv_precision":
        return (
          <select aria-label="KV precision" value={String(p.target)}
                  onChange={(e) => set(i, { ...p, target: e.target.value })}>
            {KV_LADDER.map((d) => <option key={d} value={d}>{KV_NAMES[d]}</option>)}
          </select>
        );
      case "concurrency": {
        const t = p.target as { sequences: number; kv_reserve?: number };
        return (
          <span>
            <input aria-label="sequences" type="number" min={1} value={t.sequences}
                   onChange={(e) => {
                     const v = Math.max(1, Math.round(Number(e.target.value) || 1));
                     set(i, { ...p, target: { sequences: v, kv_reserve: Math.min(t.kv_reserve ?? 1, v) } });
                   }} /> at once, sharing{" "}
            <input aria-label="KV reserve" type="number" min={1} max={t.sequences} step={0.5}
                   value={t.kv_reserve ?? 1}
                   onChange={(e) => {
                     const v = Number(e.target.value);
                     if (Number.isFinite(v) && v >= 1 && v <= t.sequences) set(i, { ...p, target: { ...t, kv_reserve: v } });
                   }} />x the KV
          </span>
        );
      }
      case "quality":
        return (
          <span>
            <select aria-label="quality measure" value={p.measure ?? "bpw"}
                    onChange={(e) => set(i, { ...p, measure: e.target.value,
                                              target: e.target.value === "bpw" ? DEFAULT_QUALITY : p.target === DEFAULT_QUALITY ? 0 : p.target })}>
              {measures.map((m) => <option key={m} value={m}>{MEASURES[m] ?? m}</option>)}
            </select>{" "}
            {(p.measure ?? "bpw") === "bpw" && (
              <label className="check">
                <input type="checkbox" checked={p.target === DEFAULT_QUALITY}
                       onChange={(e) => set(i, { ...p, target: e.target.checked ? DEFAULT_QUALITY : 4 })} /> default
              </label>
            )}
            {p.target !== DEFAULT_QUALITY && (
              <input aria-label="quality" type="number" min={0} step={(p.measure ?? "bpw") === "bpw" ? 0.25 : 0.001}
                     value={Number(p.target)}
                     onChange={(e) => {
                       const v = Number(e.target.value);
                       if (Number.isFinite(v) && v >= 0) set(i, { ...p, target: v });
                     }} />
            )}
          </span>
        );
    }
  };

  return (
    <div className="priorities">
      <ol className="prioritylist">
        {items.map((p, i) => (
          <li key={i} className={dragging === i ? "dragging" : ""}
              draggable={i !== last}
              onDragStart={() => setDragging(i)}
              onDragOver={(e) => { if (dragging !== null) e.preventDefault(); }}
              onDrop={() => { if (dragging !== null) move(dragging, i); setDragging(null); }}
              onDragEnd={() => setDragging(null)}>
            <span className="handle" aria-hidden title={i === last ? "always last" : "drag to reorder"}>
              {i === last ? "·" : "⠿"}</span>
            {i === last ? (
              <span>
                best possible{" "}
                <select aria-label="best possible of" value={p.attribute}
                        onChange={(e) => set(i, { attribute: e.target.value as Attribute, best: true,
                                                  ...(e.target.value === "quality" ? { measure: "bpw" } : {}) })}>
                  {ATTRIBUTES.filter((a) => a !== "concurrency").map((a) => <option key={a} value={a}>{ATTRIBUTE_LABELS[a]}</option>)}
                </select>
              </span>
            ) : (
              <span>
                <select aria-label={`item ${i + 1}`} value={p.attribute}
                        onChange={(e) => set(i, fresh(e.target.value as Attribute, contexts))}>
                  {ATTRIBUTES.map((a) => <option key={a} value={a}>{ATTRIBUTE_LABELS[a]}</option>)}
                </select>{" "}
                {/* Best possible before the last -- as a list migrated from an order of
                    priorities has: no target to edit until one is given. */}
                {p.best ? (
                  <>best possible{" "}
                    <button className="add" onClick={() => set(i, fresh(p.attribute, contexts))}>
                      give a target</button></>
                ) : <>at least {editor(p, i)}</>}
              </span>
            )}
            {i !== last && (
              <span className="moves">
                <button className="add" aria-label="up" disabled={i === 0} onClick={() => move(i, i - 1)}>↑</button>
                <button className="add" aria-label="down" disabled={i >= last - 1} onClick={() => move(i, i + 1)}>↓</button>
                <button className="add" aria-label="remove" onClick={() => onChange(items.filter((_, j) => j !== i))}>×</button>
              </span>
            )}
          </li>
        ))}
      </ol>
      <div className="row">
        <span className="quiet">Add:</span>
        {ATTRIBUTES.map((a) => (
          <button key={a} className="add"
                  onClick={() => onChange([...items.slice(0, last), fresh(a, contexts), items[last]])}>
            + {ATTRIBUTE_LABELS[a]}</button>
        ))}
      </div>
      {warnings.map((w) => <p key={w} className="warn">{w}</p>)}
    </div>
  );
}
