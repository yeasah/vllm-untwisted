// How the guide chooses a quant (docs/design.md, "Choosing a quant by quality"): exactly, by
// a bit-rate floor within one quant, or by evals within one family -- limits picked off a chart
// of what exists, and the metric "quality" means when it is a priority. A rule is resolved by
// the manager as it changes, so the chart shows what it allows.
import { useState } from "react";
import type { EvalMember, Evals, Limit, Selected } from "../api/client";
import {
  formatMetric, LOWER_IS_BETTER, METRIC_LABELS, type Metric, QualityChart, shortLabel, valueOf,
} from "../components/QualityChart";

export type QuantMode = "exact" | "bits" | "evals";

export interface Rule {
  family: string;
  use: "agentic" | "chat";
  rank_by: string;
  limits: Limit[];
}

const METRICS: Metric[] = ["kld", "retention", "confident_errors"];
const MEANING: Record<string, string> = {
  kld: "how far its next-token predictions drift from the unquantized model's, weighted for the use",
  retention: "of the facts the unquantized model knows, the share it still gets right",
  confident_errors: "how often it answers wrong with confidence -- the errors that mislead",
  bits: "the bit rate, where nothing better is known",
};

export function QuantRule({ mode, onMode, minBits, onMinBits, bits, rule, onRule, chart, onChart,
                            evals, selected }: {
  mode: QuantMode;
  onMode: (m: QuantMode) => void;
  minBits: number;
  onMinBits: (b: number) => void;
  /** The bit rates the chosen quant's revisions have. */
  bits: number[];
  rule: Rule;
  onRule: (r: Rule) => void;
  chart: Metric;
  onChart: (m: Metric) => void;
  evals: Evals | null;
  selected: Selected | null;
}) {
  const members = evals?.checkpoints ?? [];
  const families = [...new Set(members.filter((m) => m.quant && m.family).map((m) => m.family!))];
  const allowed = new Set((selected?.choices ?? []).map((c) => c.scores.label ?? ""));
  const set = (change: Partial<Rule>) => onRule({ ...rule, ...change });

  /** A point clicked on the chart: a limit on the metric shown, replacing any on it. */
  const pick = (m: EvalMember) => {
    const mine = m.family === rule.family && m.quant !== null;
    const v = valueOf(m, chart, rule.use);
    const limit: Limit = mine
      ? { metric: chart, ...(LOWER_IS_BETTER[chart] ? { at_most: v! } : { at_least: v! }) }
      : { metric: chart, no_worse_than: m.label };
    set({ limits: [...rule.limits.filter((l) => l.metric !== chart), limit] });
  };

  return (
    <div className="quantrule">
      <div className="row">
        <span className="quiet">Choose the quant:</span>
        {(["exact", "bits", "evals"] as const).map((m) => (
          <label key={m} className="check"
                 title={m === "evals" && !evals?.available ? evals?.why ?? "no eval set for this model" : undefined}>
            <input type="radio" name="quantmode" checked={mode === m}
                   disabled={m === "evals" && !evals?.available} onChange={() => onMode(m)} />
            {{ exact: "exactly", bits: "by bit rate", evals: "by quality evals" }[m]}
          </label>
        ))}
      </div>

      {mode === "bits" && (
        <div className="row">
          <label>At least
            <select value={minBits} onChange={(e) => onMinBits(Number(e.target.value))}>
              {bits.map((b) => <option key={b} value={b}>{b.toFixed(2)} bpw</option>)}
            </select>
          </label>
          <span className="hint">
            {selected?.choices.length
              ? `allows ${selected.choices.map((c) => c.revision).join(", ")}; the survey predicts each`
              : selected?.why ?? ""}
          </span>
        </div>
      )}

      {mode === "evals" && evals?.available && (
        <>
          <p className="quiet">{summary(members, rule)}</p>
          <div className="row">
            <label>Family
              <select value={rule.family} onChange={(e) => set({ family: e.target.value, limits: [] })}>
                {families.map((f) => <option key={f} value={f}>{f.toUpperCase()}</option>)}
              </select>
            </label>
            <label>Used for
              <select value={rule.use} onChange={(e) => set({ use: e.target.value as Rule["use"] })}>
                <option value="agentic">agent work (tools, code)</option>
                <option value="chat">conversation</option>
              </select>
            </label>
            <label>Quality means
              <select value={rule.rank_by} onChange={(e) => set({ rank_by: e.target.value })}>
                {[...METRICS, "bits"].map((m) => <option key={m} value={m}>{METRIC_LABELS[m]}</option>)}
              </select>
            </label>
          </div>
          <p className="quiet">Quality, when it is a priority, is {METRIC_LABELS[rule.rank_by]}: {MEANING[rule.rank_by]}.</p>
          <div className="row tabs">
            {METRICS.map((m) => (
              <button key={m} className={m === chart ? "on" : ""} onClick={() => onChart(m)}>
                {METRIC_LABELS[m]}
              </button>
            ))}
            <span className="quiet">-- click a point to make it a limit</span>
          </div>
          <QualityChart members={members} metric={chart} use={rule.use} family={rule.family}
                        allowed={allowed} limits={rule.limits} onPick={pick} />
          <Limits limits={rule.limits} members={members} onChange={(limits) => set({ limits })} />
          <p className="quiet">
            {selected?.choices.length
              ? `The limits allow ${selected.choices.length} of the ${rule.family.toUpperCase()} quants evaluated, `
                + `best ${shortLabel(selected.choices[0].scores.label ?? "")}`
                + (selected.choices.some((c) => c.stale)
                  ? "; some were evaluated on weights since replaced, and are kept" : "")
              : selected?.why ?? ""}
          </p>
        </>
      )}
    </div>
  );
}

function summary(members: EvalMember[], rule: Rule): string {
  const mine = members.filter((m) => m.family === rule.family && m.quant);
  const range = (vals: (number | null)[], metric: string) => {
    const v = vals.filter((x): x is number => x != null);
    return v.length ? `${formatMetric(metric, Math.min(...v))} to ${formatMetric(metric, Math.max(...v))}` : null;
  };
  const kept = range(mine.map((m) => m.retention), "retention");
  const kld = range(mine.map((m) => m.kld[rule.use]), "kld");
  return `${mine.length} ${rule.family.toUpperCase()} quants evaluated`
    + (kept ? `; they keep ${kept} of facts` : "") + (kld ? `; KLD ${kld}` : "") + ".";
}

/** The rule's limits, each removable, and a way to add one by hand. */
function Limits({ limits, members, onChange }: {
  limits: Limit[];
  members: EvalMember[];
  onChange: (l: Limit[]) => void;
}) {
  const [metric, setMetric] = useState<Metric>("retention");
  const [kind, setKind] = useState<"value" | "ref">("value");
  const [value, setValue] = useState("");
  const [ref, setRef] = useState("");
  const add = () => {
    const limit: Limit = kind === "ref"
      ? { metric, no_worse_than: ref }
      : { metric, ...(LOWER_IS_BETTER[metric] ? { at_most: Number(value) } : { at_least: Number(value) }) };
    onChange([...limits.filter((l) => l.metric !== metric), limit]);
    setValue("");
  };
  const ok = kind === "ref" ? !!ref : value.trim() !== "" && Number.isFinite(Number(value));
  return (
    <div className="row limits">
      <span className="quiet">Limits:</span>
      {limits.length === 0 && <span className="quiet">none</span>}
      {limits.map((l) => (
        <span key={l.metric} className="pill">
          {METRIC_LABELS[l.metric]} {l.no_worse_than ? `no worse than ${shortLabel(l.no_worse_than)}`
            : l.at_most != null ? `at most ${formatMetric(l.metric, l.at_most)}`
            : `at least ${formatMetric(l.metric, l.at_least)}`}
          <button onClick={() => onChange(limits.filter((x) => x !== l))} title="drop">×</button>
        </span>
      ))}
      <select value={metric} onChange={(e) => setMetric(e.target.value as Metric)} aria-label="limit metric">
        {METRICS.map((m) => <option key={m} value={m}>{METRIC_LABELS[m]}</option>)}
      </select>
      <select value={kind} onChange={(e) => setKind(e.target.value as "value" | "ref")} aria-label="limit kind">
        <option value="value">{LOWER_IS_BETTER[metric] ? "at most" : "at least"}</option>
        <option value="ref">no worse than</option>
      </select>
      {kind === "value" ? (
        <input value={value} onChange={(e) => setValue(e.target.value)} aria-label="limit value"
               placeholder={metric === "kld" ? "e.g. 0.005" : "e.g. 0.95"} />
      ) : (
        <select value={ref} onChange={(e) => setRef(e.target.value)} aria-label="limit reference">
          <option value="">choose…</option>
          {members.map((m) => <option key={m.label} value={m.label}>{shortLabel(m.label)}</option>)}
        </select>
      )}
      <button className="add" disabled={!ok} onClick={add}>+ limit</button>
    </div>
  );
}
