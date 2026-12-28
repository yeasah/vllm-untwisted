import type { EvalMember, Limit } from "../api/client";
import { formatMetric, LOWER_IS_BETTER, METRIC_LABELS, type Metric, QualityChart, shortLabel, valueOf } from "./QualityChart";
import { DEFAULT_QUALITY, MEASURES, type PriorityItem } from "./PriorityList";

/** What quality can be reached for in, for a model: its family's bit rates, the default
 * one for its size, and -- where there is an eval set -- the set's members. */
export interface QualityContext {
  /** The bit rates of the family's quants, any order. */
  bits: number[];
  /** What the default comes to here (`priorities.default_bits`); null where the size is
   * not known. */
  defaultBits: number | null;
  members?: EvalMember[];
  use?: "agentic" | "chat";
  family?: string;
}

const MEANING: Record<string, string> = {
  bpw: "the bit rate: more keeps more of the model, where nothing better is known",
  kld: "how far its next-token predictions drift from the unquantized model's, weighted for the use",
  retention: "of the facts the unquantized model knows, the share it still gets right",
  confident_errors: "how often it answers wrong with confidence -- the errors that mislead",
};

/** The default quality by size, as `practical.Params` reasons: 4 bpw under 5B parameters,
 * 2 from 100B, 3 between -- small models are hurt most by low rates. */
export function defaultBits(parameters: number | null | undefined): number | null {
  if (!parameters) return null;
  return parameters < 5e9 ? 4 : parameters >= 100e9 ? 2 : 3;
}

/** A quality item, in one measure: a bit rate on the family's rungs, or a figure on the eval
 * set's chart -- one of the family's own points as its value, a reference as "no worse
 * than" it -- and how many of the family's quants that leaves meeting it. */
export function QualityEditor({ item, onChange, measures, ctx }: {
  item: PriorityItem;
  onChange: (p: PriorityItem) => void;
  measures: string[];
  ctx: QualityContext;
}) {
  const measure = item.measure ?? "bpw";
  const members = ctx.members ?? [];
  const use = ctx.use ?? "chat";
  const family = members.filter((m) => m.family === ctx.family && m.quant !== null);

  /** A start for a measure newly chosen: the default bit rate, or the family's middle. */
  const fresh = (m: string): PriorityItem => {
    if (m === "bpw") return { attribute: "quality", measure: m, target: DEFAULT_QUALITY };
    const vs = family.map((x) => valueOf(x, m as Metric, use)).filter((v): v is number => v != null)
      .sort((a, b) => a - b);
    return { attribute: "quality", measure: m, target: vs.length ? vs[Math.floor(vs.length / 2)] : 0 };
  };

  return (
    <div className="qualityeditor">
      <div className="row tabs">
        {measures.map((m) => (
          <button key={m} className={m === measure ? "on" : ""} aria-pressed={m === measure}
                  onClick={() => m !== measure && onChange(fresh(m))}>{MEASURES[m] ?? m}</button>
        ))}
      </div>
      <p className="quiet">{MEANING[measure]}.</p>
      {measure === "bpw"
        ? <BitRates item={item} onChange={onChange} ctx={ctx} />
        : <Figures item={item} onChange={onChange} metric={measure as Metric} members={members}
                   family={family} use={use} familyName={ctx.family ?? ""} />}
    </div>
  );
}

function BitRates({ item, onChange, ctx }: {
  item: PriorityItem; onChange: (p: PriorityItem) => void; ctx: QualityContext;
}) {
  const rungs = [...new Set(ctx.bits)].sort((a, b) => a - b);
  const isDefault = item.target === DEFAULT_QUALITY;
  const target = isDefault ? ctx.defaultBits : Number(item.target);
  const meeting = target == null ? null : rungs.filter((b) => b >= target - 1e-9).length;
  return (
    <>
      <div className="row rungs">
        <button className={isDefault ? "on" : ""} aria-pressed={isDefault}
                onClick={() => onChange({ ...item, target: DEFAULT_QUALITY })}
                title="by the model's size: 4 bpw under 5B parameters, 3 between, 2 from 100B">
          default{ctx.defaultBits != null ? ` (${ctx.defaultBits} bpw here)` : ""}</button>
        {rungs.map((b) => (
          <button key={b} className={!isDefault && Math.abs(Number(item.target) - b) < 1e-9 ? "on" : ""}
                  onClick={() => onChange({ ...item, target: b })}>{b.toFixed(2)}</button>
        ))}
      </div>
      <label className="field">at least
        <input aria-label="quality" type="number" min={0} step={0.25} value={target ?? ""}
               onChange={(e) => {
                 const v = Number(e.target.value);
                 if (Number.isFinite(v) && v >= 0) onChange({ ...item, target: v });
               }} /> bpw
      </label>
      {meeting != null && rungs.length > 0 && (
        <p className="quiet">{meeting} of the family's {rungs.length} bit rates meet it.</p>
      )}
    </>
  );
}

function Figures({ item, onChange, metric, members, family, use, familyName }: {
  item: PriorityItem; onChange: (p: PriorityItem) => void; metric: Metric;
  members: EvalMember[]; family: EvalMember[]; use: "agentic" | "chat"; familyName: string;
}) {
  const lower = LOWER_IS_BETTER[metric];
  const ref = typeof item.target === "object" && item.target
    ? (item.target as { no_worse_than?: string }).no_worse_than : undefined;
  const refMember = ref ? members.find((m) => m.label === ref) : undefined;
  const value = ref ? (refMember ? valueOf(refMember, metric, use) : null) : Number(item.target);
  const meets = (m: EvalMember) => {
    const v = valueOf(m, metric, use);
    return v != null && value != null && (lower ? v <= value + 1e-12 : v >= value - 1e-12);
  };
  const allowed = new Set(family.filter(meets).map((m) => m.label));
  const limit: Limit = ref ? { metric, no_worse_than: ref }
    : lower ? { metric, at_most: value ?? 0 } : { metric, at_least: value ?? 0 };
  const scored = family.filter((m) => valueOf(m, metric, use) != null);
  // KLD as itself, to four figures; the shares as percentages, to a tenth.
  const pct = metric !== "kld";
  const shown = value == null ? "" : pct ? +(value * 100).toFixed(1) : +value.toPrecision(4);
  return (
    <>
      {members.length > 0 && (
        <QualityChart members={members} metric={metric} use={use} family={familyName}
                      allowed={allowed} limits={[limit]}
                      onPick={(m) => onChange(m.family === familyName && m.quant !== null
                        ? { ...item, target: valueOf(m, metric, use) }
                        : { ...item, target: { no_worse_than: m.label } })} />
      )}
      <div className="row">
        <label className="field">{lower ? "at most" : "at least"}
          <input aria-label="quality" type="number" min={0} max={pct ? 100 : undefined}
                 step={pct ? 0.1 : 0.001} value={ref ? "" : shown}
                 placeholder={ref ? String(shown) : undefined}
                 onChange={(e) => {
                   const v = Number(e.target.value);
                   if (Number.isFinite(v) && v >= 0 && (!pct || v <= 100)) {
                     onChange({ ...item, target: pct ? v / 100 : v });
                   }
                 }} />{pct ? "%" : ""} {METRIC_LABELS[metric]}
        </label>
        {ref && <span>no worse than <b>{shortLabel(ref)}</b> ({formatMetric(metric, value)})</span>}
      </div>
      <p className="quiet">
        {scored.length
          ? `${allowed.size} of the ${scored.length} ${familyName} quants scored meet it. `
          : `No ${familyName} quant is scored for ${METRIC_LABELS[metric]}. `}
        Click one of the family's points for its value, or a reference for "no worse than" it.
      </p>
    </>
  );
}
