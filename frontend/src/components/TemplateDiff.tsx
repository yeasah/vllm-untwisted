// A chat template beside the base model's own, line by line: what someone deciding whether to
// run a third party's template reads. A template is a program run on every request -- it
// decides exactly what the model is shown -- so the question is what it changes, and the
// base model's (the one engines start with) is what it changes it from.
import { useState } from "react";
import { api, type TemplateCompare, type TemplateSide } from "../api/client";

export type DiffLine = { kind: "same" | "add" | "del"; text: string };

/** The lines of `a` and `b` as a shortest edit, by longest common subsequence: templates run
 * to hundreds of lines, not thousands, so the table is small. */
export function diffLines(a: string, b: string): DiffLine[] {
  const x = a.split("\n"), y = b.split("\n");
  const n = x.length, m = y.length;
  // lcs[i * (m + 1) + j]: the common subsequence of x[i..] and y[j..].
  const lcs = new Int32Array((n + 1) * (m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      lcs[i * (m + 1) + j] = x[i] === y[j] ? lcs[(i + 1) * (m + 1) + j + 1] + 1
        : Math.max(lcs[(i + 1) * (m + 1) + j], lcs[i * (m + 1) + j + 1]);
    }
  }
  const out: DiffLine[] = [];
  let i = 0, j = 0;
  while (i < n || j < m) {
    if (i < n && j < m && x[i] === y[j]) { out.push({ kind: "same", text: x[i] }); i++; j++; }
    else if (j < m && (i >= n || lcs[i * (m + 1) + j + 1] > lcs[(i + 1) * (m + 1) + j])) {
      out.push({ kind: "add", text: y[j++] });
    } else out.push({ kind: "del", text: x[i++] });
  }
  return out;
}

/** Lines of context kept around each change; longer unchanged runs are folded. */
const CONTEXT = 3;

type Shown = DiffLine | { kind: "fold"; count: number; at: number };

function folded(lines: DiffLine[]): Shown[] {
  const near = lines.map(() => false);
  lines.forEach((l, k) => {
    if (l.kind === "same") return;
    for (let d = -CONTEXT; d <= CONTEXT; d++) if (lines[k + d]) near[k + d] = true;
  });
  const out: Shown[] = [];
  for (let k = 0; k < lines.length;) {
    if (near[k] || lines[k].kind !== "same") { out.push(lines[k++]); continue; }
    const at = k;
    while (k < lines.length && !near[k] && lines[k].kind === "same") k++;
    out.push({ kind: "fold", count: k - at, at });
  }
  return out;
}

const where = (s: TemplateSide) =>
  `${s.repo ?? "?"}${s.path ? ` ${s.path}` : ""}${s.revision ? ` @ ${s.revision.slice(0, 12)}` : ""}`
  + (s.pinned ? " (pinned)" : "");

/** The comparison, fetched when asked for -- it reads both templates from the hub. */
export function TemplateDiff({ model, of, label = "Compare with the base model's template" }: {
  model: string;
  of: { repo: string } | { entry: string };
  label?: string;
}) {
  const [got, setGot] = useState<TemplateCompare | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState(false);
  const [all, setAll] = useState(false);
  const show = () => {
    setOpen(!open);
    if (got || busy) return;
    setBusy(true);
    api.compareTemplates(model, of).then(setGot).catch((e) => setError(String(e?.message ?? e)))
      .finally(() => setBusy(false));
  };
  return (
    <div className="templatediff">
      <button onClick={show}>{open ? "Hide the comparison" : label}</button>
      {open && busy && <p className="quiet">Reading both templates…</p>}
      {open && error && <p className="error">{error}</p>}
      {open && got && <Compared got={got} all={all} setAll={setAll} />}
    </div>
  );
}

function Compared({ got, all, setAll }: { got: TemplateCompare; all: boolean; setAll: (v: boolean) => void }) {
  const { base, other } = got;
  if (base.text == null || other.text == null) {
    return (
      <>
        {base.text == null && <p className="warn">The base model's template could not be read: {base.why}</p>}
        {other.text == null && <p className="warn">This template could not be read: {other.why}</p>}
      </>
    );
  }
  return <TextDiff before={base.text} after={other.text} all={all} setAll={setAll}
                   beforeLabel={`base model: ${where(base)}`} afterLabel={`this template: ${where(other)}`}
                   same="Identical to the base model's template." />;
}

/** Two texts line by line, unchanged runs folded: a template beside the base model's, or a
 * file before and after an update. */
export function TextDiff({ before, after, beforeLabel, afterLabel, same = "No difference.", all, setAll }: {
  before: string; after: string; beforeLabel: string; afterLabel: string; same?: string;
  all: boolean; setAll: (v: boolean) => void;
}) {
  const lines = diffLines(before, after);
  const added = lines.filter((l) => l.kind === "add").length;
  const removed = lines.filter((l) => l.kind === "del").length;
  const shown: Shown[] = all ? lines : folded(lines);
  return (
    <>
      <p className="quiet">
        <span className="diffdel">− {beforeLabel}</span><br />
        <span className="diffadd">+ {afterLabel}</span><br />
        {added || removed ? `${added} lines added, ${removed} removed.` : same}
        {(added || removed) && lines.length > shown.length
          ? <> <button onClick={() => setAll(true)}>show every line</button></> : null}
      </p>
      {(added || removed) ? (
        <pre className="diff" aria-label="template differences">
          {shown.map((l, k) => l.kind === "fold"
            ? <div key={k} className="difffold">… {l.count} unchanged lines</div>
            : <div key={k} className={l.kind === "add" ? "diffadd" : l.kind === "del" ? "diffdel" : ""}>
                {l.kind === "add" ? "+ " : l.kind === "del" ? "− " : "  "}{l.text}
              </div>)}
        </pre>
      ) : null}
    </>
  );
}
