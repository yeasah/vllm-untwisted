// Which quants an intent may use (docs/design/priorities.md, "The list": the quant item, the
// one hard requirement). Any quant of a family -- narrowed to some of its lines (SC, SCP, a
// publisher's) where that means something to whoever chooses -- or one quant exactly. How
// good a quant is to reach for is the priorities' (their quality items), not this: a rule
// here only names the lines, and every quant they allow is the fit's to choose among.
import type { ReactNode } from "react";
import type { Evals, Ladder, Limit, Selected } from "../api/client";

export type QuantMode = "exact" | "bits" | "evals";

export interface Rule {
  family: string;
  use: "agentic" | "chat";
  rank_by: string;
  limits: Limit[];
}

export function QuantRule({ mode, onMode, families, ladders, lines, onLines, rule, onRule, evals,
                            selected, exact }: {
  mode: QuantMode;
  onMode: (m: QuantMode) => void;
  /** The families the model's quants are in, and the family's quant lines. */
  families: string[];
  ladders: Ladder[];
  /** The quant lines a rule keeps to (ids), or null for all of the family's. */
  lines: string[] | null;
  onLines: (l: string[] | null) => void;
  rule: Rule;
  onRule: (r: Rule) => void;
  evals: Evals | null;
  selected: Selected | null;
  /** The pickers for one quant exactly. */
  exact: ReactNode;
}) {
  const family = rule.family.toUpperCase();
  const toggle = (id: string, on: boolean) => {
    const now = lines ?? ladders.map((l) => l.id);
    const next = on ? [...now, id] : now.filter((x) => x !== id);
    onLines(next.length === ladders.length ? null : next.length ? next : now);
  };
  // By the eval set where there is one -- its measures the quality items' -- else by bit rate.
  const ruled: QuantMode = evals?.available ? "evals" : "bits";
  const bits = (selected?.choices ?? []).map((c) => c.scores.bits ?? c.quality)
    .filter((b): b is number => typeof b === "number");

  return (
    <div className="quantrule">
      {mode !== "exact" ? (
        <>
          <div className="row">
            <span className="quiet">Any quant of</span>
            {families.length > 1 ? (
              <label>Family
                <select value={rule.family} onChange={(e) => { onRule({ ...rule, family: e.target.value, limits: [] }); onLines(null); }}>
                  {families.map((f) => <option key={f} value={f}>{f.toUpperCase()}</option>)}
                </select>
              </label>
            ) : <b>{family}</b>}
          </div>
          {ladders.length > 1 && (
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
          )}
          <p className="quiet">
            {selected?.choices.length
              ? `${selected.choices.length} ${family} quant${selected.choices.length > 1 ? "s" : ""}`
                + (bits.length ? `, ${Math.min(...bits).toFixed(2)} to ${Math.max(...bits).toFixed(2)} bpw` : "")
                + ": the fit chooses among them as the priorities ask, one predicted from another"
              : selected?.why ?? ""}
          </p>
          <button className="add" onClick={() => onMode("exact")}>choose one quant exactly instead</button>
        </>
      ) : (
        <>
          {exact}
          <button className="add" onClick={() => onMode(ruled)}>any quant of the family instead</button>
        </>
      )}
    </div>
  );
}
