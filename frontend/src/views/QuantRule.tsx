// How the guide chooses a quant (docs/design.md, "Choosing a quant by quality"). Upfront, by
// a rule within a family: by quality evals -- limits picked off a chart of what exists, and the
// metric "quality" means when it is a priority -- or by a bit-rate floor. Which quant lines
// (SC, SCP, a publisher's) and one quant exactly are there for whoever knows what they mean,
// under "advanced". A rule is resolved by the manager as it changes, so what is shown is what
// it allows.
import type { ReactNode } from "react";
import { useState } from "react";
import type { EvalMember, Evals, Ladder, Limit, Selected } from "../api/client";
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

export function QuantRule({ mode, onMode, families, ladders, lines, onLines, minBits, onMinBits,
                            bits, rule, onRule, chart, onChart, evals, selected, exact }: {
  mode: QuantMode;
  onMode: (m: QuantMode) => void;
  /** The families the model's quants are in, and the family's quant lines. */
  families: string[];
  ladders: Ladder[];
  /** The quant lines a rule keeps to (ids), or null for all of the family's. */
  lines: string[] | null;
  onLines: (l: string[] | null) => void;
  minBits: number;
  onMinBits: (b: number) => void;
  /** The bit rates the family's quants come in. */
  bits: number[];
  rule: Rule;
  onRule: (r: Rule) => void;
  chart: Metric;
  onChart: (m: Metric) => void;
  evals: Evals | null;
  selected: Selected | null;
  /** The pickers for one quant exactly. */
  exact: ReactNode;
}) {
  const members = (evals?.checkpoints ?? []).filter(
    (m) => !lines || !m.quant || m.family !== rule.family || lines.includes(m.quant.id));
  const allowed = selected ? new Set(selected.choices.map((c) => c.scores.label ?? "")) : null;
  const set = (change: Partial<Rule>) => onRule({ ...rule, ...change });
  const family = rule.family.toUpperCase();

  /** A point clicked on the chart: a limit on the metric shown, replacing any on it. */
  const pick = (m: EvalMember) => {
    const mine = m.family === rule.family && m.quant !== null;
    const v = valueOf(m, chart, rule.use);
    const limit: Limit = mine
      ? { metric: chart, ...(LOWER_IS_BETTER[chart] ? { at_most: v! } : { at_least: v! }) }
      : { metric: chart, no_worse_than: m.label };
    set({ limits: [...rule.limits.filter((l) => l.metric !== chart), limit] });
  };
  const toggle = (id: string, on: boolean) => {
    const now = lines ?? ladders.map((l) => l.id);
    const next = on ? [...now, id] : now.filter((x) => x !== id);
    onLines(next.length === ladders.length ? null : next.length ? next : now);
  };

  return (
    <div className="quantrule">
      {mode !== "exact" && (
        <div className="row">
          <span className="quiet">Choose the quant:</span>
          {(["evals", "bits"] as const).map((m) => (
            <label key={m} className="check"
                   title={m === "evals" && !evals?.available ? evals?.why ?? "no eval set for this model" : undefined}>
              <input type="radio" name="quantmode" checked={mode === m}
                     disabled={m === "evals" && !evals?.available} onChange={() => onMode(m)} />
              {{ evals: "by quality evals", bits: "by bit rate" }[m]}
            </label>
          ))}
          {families.length > 1 ? (
            <label>Family
              <select value={rule.family} onChange={(e) => { set({ family: e.target.value, limits: [] }); onLines(null); }}>
                {families.map((f) => <option key={f} value={f}>{f.toUpperCase()}</option>)}
              </select>
            </label>
          ) : <span className="quiet">among {lines ? "some" : "all"} {family} quants</span>}
        </div>
      )}

      {mode === "bits" && (
        <div className="row">
          <label>At least
            <select value={minBits} onChange={(e) => onMinBits(Number(e.target.value))}>
              {bits.map((b) => <option key={b} value={b}>{b.toFixed(2)} bpw</option>)}
            </select>
          </label>
          <span className="quiet">
            {selected?.choices.length
              ? `allows ${selected.choices.length} ${family} quant${selected.choices.length > 1 ? "s" : ""}, `
                + `${bits.length ? `${selected.choices.at(-1)!.quality?.toFixed(2)} to ${selected.choices[0].quality?.toFixed(2)} bpw` : ""}`
                + "; a survey predicts each from one start"
              : selected?.why ?? ""}
          </span>
        </div>
      )}

      {mode === "evals" && evals?.available && (
        <>
          <p className="quiet">{summary(members, rule)}</p>
          <div className="row">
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
              ? `The limits allow ${selected.choices.length} of the ${family} quants evaluated, `
                + `best ${shortLabel(selected.choices[0].scores.label ?? "")}`
                + (selected.choices.some((c) => c.stale)
                  ? "; some were evaluated on weights since replaced, and are kept" : "")
              : selected?.why ?? "Working out what the limits allow…"}
          </p>
        </>
      )}

      <details className="advanced" open={mode === "exact" || lines !== null}>
        <summary>Advanced: particular quant lines, or one quant exactly</summary>
        {mode !== "exact" ? (
          <>
            <div className="row">
              <span className="quiet">Only these {family} quant lines:</span>
              {ladders.map((l) => (
                <label key={l.id} className="check" title={l.repo}>
                  <input type="checkbox" checked={!lines || lines.includes(l.id)}
                         onChange={(e) => toggle(l.id, e.target.checked)} />
                  {l.name} <span className="quiet">({l.revisions.length})</span>
                </label>
              ))}
            </div>
            <button className="add" onClick={() => onMode("exact")}>choose one quant exactly instead</button>
          </>
        ) : (
          <>
            {exact}
            <button className="add" onClick={() => onMode(evals?.available ? "evals" : "bits")}>
              choose by a rule instead
            </button>
          </>
        )}
      </details>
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
