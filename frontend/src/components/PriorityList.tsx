import { useEffect, useState } from "react";
import { api } from "../api/client";
import { ConcurrencyEditor } from "./ConcurrencyEditor";
import { Modal } from "./Modal";
import { formatMetric, shortLabel } from "./QualityChart";
import { type QualityContext, QualityEditor } from "./QualityEditor";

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
export const KV_LADDER = ["auto", "manifold_5b5b_fp16", "fp8", "int8_per_token_head", "manifold_4b4b",
  "turboquant_4bit_nc", "nvfp4", "manifold_2b2b"] as const;
const KV_NAMES: Record<string, string> = {
  auto: "16-bit", manifold_5b5b_fp16: "ManifoldKV 5-bit", fp8: "fp8", int8_per_token_head: "int8",
  manifold_4b4b: "ManifoldKV 4-bit", manifold_2b2b: "ManifoldKV 2-bit", turboquant_4bit_nc: "turboquant 4-bit",
  nvfp4: "nvfp4",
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
    const t = p.target as { sequences: number; kv_reserve?: number; loras?: number; throughput?: boolean };
    return `concurrency ${t.sequences} at ${t.kv_reserve ?? 1}x`
      + ((t.loras ?? 1) > 1 ? `, ${t.loras} LoRAs a batch` : "") + (t.throughput ? ", throughput mode" : "");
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
    type T = { sequences: number; kv_reserve?: number; loras?: number; throughput?: boolean };
    const key = (x: T) => [x.sequences, x.kv_reserve ?? 1, x.loras ?? 1, x.throughput ? 1 : 0];
    const a = key(t as T), b = key(before as T);
    const i = a.findIndex((v, j) => v !== b[j]);
    return i >= 0 && a[i] > b[i];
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

/** Whether two lists ask the same, however their keys fell. */
function same(a: PriorityItem[], b: PriorityItem[]): boolean {
  const norm = (v: unknown): unknown => Array.isArray(v) ? v.map(norm)
    : v && typeof v === "object" ? Object.fromEntries(Object.entries(v).sort(([x], [y]) => x.localeCompare(y))
      .map(([key, x]) => [key, norm(x)]))
    : v;
  return JSON.stringify(norm(a)) === JSON.stringify(norm(b));
}

function k(n: number): string {
  return n >= 1024 * 1024 ? `${n / 1024 / 1024}M` : `${n / 1024}K`;
}

/** An intent's priorities, in order: each an attribute and what to reach for, met top to
 * bottom; dragged by its handle, or moved with its arrows; the last the best possible of
 * something, always. */
export function PriorityList({ items, onChange, contexts, measures = ["bpw"], quality, adapters, defaults: given }: {
  items: PriorityItem[];
  onChange: (items: PriorityItem[]) => void;
  /** The contexts the model takes, for context's selector. */
  contexts: number[];
  /** Quality's measures there are figures for: bpw always, evals' where there are evals. */
  measures?: string[];
  /** What quality's editor draws: the family's bit rates, the default here, the eval set. */
  quality?: QualityContext;
  /** The adapters the intent's modes use, by name: concurrency's LoRAs in a batch. */
  adapters?: string[];
  /** The manager's defaults, where the page has them already: else asked for here. */
  defaults?: PriorityItem[];
}) {
  // An item being dragged, and where it would land: the list is shown in that order as it
  // goes, so where a drop puts it is what is on screen before letting go.
  const [drag, setDrag] = useState<{ from: number; to: number } | null>(null);
  // The item whose editor is open: quality's and concurrency's are too much for a row.
  const [editing, setEditing] = useState<number | null>(null);
  // What a new intent starts with, as the manager has it now -- this copy until it says: a
  // list gone down a path that did not work out goes back to it, and one made before the
  // defaults changed takes the new. The whole list replaced: asked first.
  const [asked, setAsked] = useState<PriorityItem[]>(DEFAULT_PRIORITIES);
  useEffect(() => {
    if (!given) api.defaultPriorities().then((d) => d.length && setAsked(d)).catch(() => {});
  }, [given]);
  const defaults = given ?? asked;
  const [restoring, setRestoring] = useState(false);
  const atDefaults = same(items, defaults);
  const ctx: QualityContext = quality ?? { bits: [], defaultBits: null };
  /** The most context the list asks for above item `i`, for concurrency's arithmetic. */
  const contextBy = (i: number) => Math.max(0, ...items.slice(0, i)
    .filter((p) => p.attribute === "context" && !p.best).map((p) => Number(p.target))) || null;
  const edit = (i: number, label: string) => (
    <button className="add" aria-label={`edit ${label}`} onClick={() => setEditing(i)}>edit…</button>
  );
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
  // Each row's item, by its place in the list as shown: the order a drop would make.
  const shown = items.map((_, i) => i);
  if (drag) shown.splice(drag.to, 0, ...shown.splice(drag.from, 1));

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
        const t = p.target as { sequences: number; kv_reserve?: number; loras?: number; throughput?: boolean };
        return <span>{t.sequences} at once, sharing {t.kv_reserve ?? 1}× the KV
          {(t.loras ?? 1) > 1 ? `, ${t.loras} LoRAs a batch` : ""}{t.throughput ? ", then throughput mode" : ""}{" "}
          {edit(i, "concurrency")}</span>;
      }
      case "quality": {
        const m = p.measure ?? "bpw";
        const t = p.target;
        const v = t === DEFAULT_QUALITY
          ? `the default${m === "bpw" && ctx.defaultBits != null ? ` (${ctx.defaultBits} bpw here)` : ""}`
          : typeof t === "object" && t ? `no worse than ${shortLabel(String((t as { no_worse_than?: string }).no_worse_than))}`
          : m === "bpw" ? `${Number(t).toFixed(2)} bpw` : `${formatMetric(m, Number(t))} ${MEASURES[m] ?? m}`;
        return <span>{v} {edit(i, "quality")}</span>;
      }
    }
  };

  return (
    <div className="priorities">
      <ol className="prioritylist">
        {shown.map((i, at) => { const p = items[i]; return (
          <li key={i} className={drag?.from === i ? "dragging" : ""}
              draggable={i !== last}
              onDragStart={(e) => { e.dataTransfer.effectAllowed = "move"; setDrag({ from: i, to: i }); }}
              onDragOver={(e) => {
                if (!drag) return;
                e.preventDefault();
                // Never past the last, which stays last.
                const to = Math.min(at, last - 1);
                if (to !== drag.to) setDrag({ ...drag, to });
              }}
              onDrop={(e) => { e.preventDefault(); if (drag) move(drag.from, drag.to); setDrag(null); }}
              onDragEnd={() => setDrag(null)}>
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
        ); })}
      </ol>
      <div className="row">
        <span className="quiet">Add:</span>
        {ATTRIBUTES.map((a) => (
          <button key={a} className="add"
                  onClick={() => onChange([...items.slice(0, last), fresh(a, contexts), items[last]])}>
            + {ATTRIBUTE_LABELS[a]}</button>
        ))}
        <span className="restore">
          {!restoring ? (
            <button className="add" disabled={atDefaults} onClick={() => setRestoring(true)}
                    title={atDefaults ? "the list is the defaults already" : "replace the whole list with what a new model starts with"}>
              restore defaults</button>
          ) : (
            <span className="confirm">
              replace the whole list with the defaults? What it asks now is lost.{" "}
              <button onClick={() => { setRestoring(false); setEditing(null); onChange(defaults); }}>restore</button>
              <button className="add" onClick={() => setRestoring(false)}>cancel</button>
            </span>
          )}
        </span>
      </div>
      {warnings.map((w) => <p key={w} className="warn">{w}</p>)}
      {editing !== null && items[editing] && !items[editing].best && (
        <Modal title={items[editing].attribute === "quality" ? "Quality" : "Concurrency"}
               onClose={() => setEditing(null)}>
          {items[editing].attribute === "quality"
            ? <QualityEditor item={items[editing]} onChange={(p) => set(editing, p)} measures={measures} ctx={ctx} />
            : <ConcurrencyEditor item={items[editing]} onChange={(p) => set(editing, p)}
                                 context={contextBy(editing)} adapters={adapters} />}
        </Modal>
      )}
    </div>
  );
}
