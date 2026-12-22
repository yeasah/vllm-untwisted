// Updates to what is in use, each reviewed and approved on its own (docs/design/catalogue.md,
// "Every update is approved"). A push to a hub repo is, for anyone following its branch, code
// and weights run at once -- no signing, no releases -- so following one trusts its publisher
// to keep their account safe for as long as it is followed. Here nothing moves until someone
// has looked: each component an engine reads (`uses.py`) is held to a commit, and a check
// says which have moved upstream and which of the files read changed; a review shows the
// commits since and each changed text file before and after; an approval takes exactly the
// commit that was reviewed.
import { useEffect, useState } from "react";
import { api, type UpdateBucket, type UpdateFile, type UpdateReview, type UpdateRow, type Updates } from "../api/client";
import { useEvents } from "../api/events";
import { Act } from "../components/Act";
import { TextDiff } from "../components/TemplateDiff";
import { ago } from "./Storage";

const KIND: Record<UpdateRow["kind"], string> = {
  weights: "weights", tables: "n-gram tables", draft: "draft model", tokenizer: "tokenizer",
  base_template: "base model's template and generation config", template: "mode template", lora: "LoRA",
};

const short = (c: string | null) => (c ? c.slice(0, 10) : "?");
const hf = (repo: string) => `https://huggingface.co/${repo}`;
const bytes = (b: number | null) => (b == null ? "?" : b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)} GiB`
  : b >= 2 ** 20 ? `${(b / 2 ** 20).toFixed(1)} MiB` : `${(b / 1024).toFixed(1)} KiB`);

/** Files a review can show as text: small, and not weights. */
const TEXT_LIMIT = 512 * 1024;
const BINARY = /\.(safetensors|bin|gguf|pt|pth|onnx|msgpack|h5|npz|model)$/i;
export const showable = (f: UpdateFile) =>
  !BINARY.test(f.path) && Math.max(f.old_size ?? 0, f.new_size ?? 0) <= TEXT_LIMIT;

export function UpdatesCheck() {
  const [found, setFound] = useState<Updates | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.updates().then(setFound).catch(() => {}); }, []);
  useEvents("updates.changed", ({ data }) => setFound(data as unknown as Updates));
  if (!found) return null;
  const pending = found.components.filter((r) => r.hub && r.held && r.hub !== r.held
                                                 && (r.changed.length || r.gone));
  const quiet = found.components.filter((r) => r.hub && r.held && r.hub !== r.held
                                               && !r.changed.length && !r.gone);
  const failed = found.components.filter((r) => r.error);
  const buckets = found.buckets.filter((b) => b.changed);
  const checking = found.state === "checking";
  return (
    <div className="updates">
      <p className="quiet">
        {found.state === "never" ? "What is in use has not been checked against the hub."
          : checking ? `Checking what is in use against the hub: ${found.components.length} of ${found.of ?? "?"}…`
          : pending.length || buckets.length
            ? `${pending.length} update${pending.length === 1 ? "" : "s"} to what is in use`
              + (buckets.length ? `, and to the ${buckets.map((b) => b.name).join(" and ")}` : "")
              + ": each held where it is until reviewed and approved."
            : `Nothing in use has changed upstream${found.checked_at ? `, as of ${ago(found.checked_at)}` : ""}.`}{" "}
        <Act className="add" disabled={checking}
             run={() => api.checkUpdates().then(setFound).catch((e) => setError(e.message))}>check for updates</Act>
      </p>
      {pending.length > 0 && (
        <p className="warn">
          An update is whatever the repo's publisher -- or anyone who has their account -- pushed: the hub
          signs nothing and has no releases. Read what each changes before taking it.
        </p>
      )}
      <ul className="updatelist">
        {pending.map((r) => <li key={r.key}><Update row={r} /></li>)}
        {buckets.map((b) => <li key={b.name}><BucketUpdate b={b} /></li>)}
      </ul>
      {quiet.length > 0 && (
        <p className="note" title={quiet.map((r) => `${r.repo}@${r.ref}`).join("\n")}>
          {quiet.length} more moved upstream without changing anything read here, and are left where they are.
        </p>
      )}
      {failed.map((r) => (
        <p key={`e-${r.key}`} className="warn"><span className="mono">{r.repo}@{r.ref}</span> could not be checked: {r.error}</p>
      ))}
      {found.buckets.filter((b) => b.error).map((b) => (
        <p key={b.name} className="warn">The {b.name} could not be checked: {b.error}</p>
      ))}
      {error && <p className="error">{error}</p>}
    </div>
  );
}

function Update({ row }: { row: UpdateRow }) {
  const [open, setOpen] = useState(false);
  return (
    <div className={`update ${open ? "open" : ""}`}>
      <div className="row updatehead">
        <span>
          <b>{KIND[row.kind]}</b> <a className="mono" href={`${hf(row.repo)}/tree/${row.ref}`} target="_blank" rel="noreferrer">
            {row.repo}{row.ref !== "main" ? `@${row.ref}` : ""}</a>
          {" "}<span className="quiet mono">{short(row.held)} → {short(row.hub)}</span>
        </span>
        <span className="badges">
          <i>{row.changed.length} file{row.changed.length === 1 ? "" : "s"} read changed</i>
          {row.weights && <i title="new weights may not measure as the old did">fits refit</i>}
          {row.gone && <i className="refused" title="the commit it is held to is no longer on the hub">history rewritten</i>}
          {row.approved && <i>approved</i>}
        </span>
        {!row.approved && <button onClick={() => setOpen(!open)}>{open ? "close" : "review"}</button>}
      </div>
      <p className="note">Used by {row.used_by.join(", ")}.</p>
      {row.approved && (
        <p className="note">
          Approved {short(row.approved.commit ?? null)}
          {row.approved.downloading ? ": downloading, and held there once it is here." : ": what starts next reads it."}
        </p>
      )}
      {open && !row.approved && <Review row={row} />}
    </div>
  );
}

function Review({ row }: { row: UpdateRow }) {
  const [got, setGot] = useState<UpdateReview | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.reviewUpdate(row.key).then(setGot).catch((e) => setError(String(e?.message ?? e))); }, [row.key]);
  if (error) return <p className="error">{error}</p>;
  if (!got) return <p className="quiet">Reading its history…</p>;
  // A template read from a path the new commit no longer has: approving reads it there, and
  // would be refused. The catalogue has to say where it went first.
  const moved = row.target === "template"
    ? row.changed.find((f) => f.change === "removed" && f.path === row.reads[0]) : undefined;
  const what = row.target === "fixed" ? null
    : row.kind === "weights" || row.kind === "draft" ? "downloads that commit, holds it there once it is here, and marks the fits on it for refit"
    : row.kind === "tables" ? "holds it there; the tables are fetched with the revision that loads them, at its next start, and the fits on it want a refit"
    : row.target === "template" ? "reads and pins the template at that commit; engines start with it from their next start"
    : "holds it there; it is fetched at its next start";
  return (
    <div className="review">
      {row.gone && (
        <p className="warn">
          The commit this is held to, {short(row.held)}, is gone from the hub: the branch's history was rewritten
          under it. What changed is compared with what the cache still holds of it.
        </p>
      )}
      <h4>Commits since {short(row.held)}{" "}
        <a href={`${hf(row.repo)}/commits/${row.ref}`} target="_blank" rel="noreferrer">history on the hub</a></h4>
      {!got.found && !row.gone && (
        <p className="warn">{short(row.held)} is not among the branch's latest commits: rewritten under it, or further back than is read.</p>
      )}
      <ul className="commits">
        {got.commits.map((c) => (
          <li key={c.id}>
            <a className="mono" href={`${hf(row.repo)}/commit/${c.id}`} target="_blank" rel="noreferrer">{short(c.id)}</a>{" "}
            <b>{c.title}</b>{" "}
            <span className="quiet">{c.authors.join(", ")}{c.date ? `, ${c.date.slice(0, 10)}` : ""}</span>
            {c.message && c.message.trim() !== c.title.trim() && <pre className="message">{c.message}</pre>}
          </li>
        ))}
      </ul>
      <h4>Files read that changed</h4>
      <ul className="changedfiles">
        {got.changed.map((f) => <li key={f.path}><ChangedFile row={row} f={f} /></li>)}
      </ul>
      {moved && (
        <p className="warn">
          <span className="mono">{moved.path}</span>, the template this reads, is not in {short(row.hub)}: the repo
          moved or removed it. Approving would be refused until the catalogue names where it is now -- the commits
          above may say -- and the check is run again.
        </p>
      )}
      {what ? (
        <div className="approve">
          <p className="quiet">Approving {what}.</p>
          <Act className="primary" disabled={!!moved}
               title={moved ? "the template's file is not in that commit" : undefined}
               run={() => api.approveUpdate(row.key, row.hub ?? "").catch((e) => setError(e.message))}>
            Approve {short(row.hub)}</Act>
        </div>
      ) : (
        <p className="quiet">The catalogue names the commit this is held to; it moves with the catalogue, not here.</p>
      )}
    </div>
  );
}

function ChangedFile({ row, f }: { row: UpdateRow; f: UpdateFile }) {
  const [texts, setTexts] = useState<{ old: string | null; new: string | null; why?: string } | null>(null);
  const [open, setOpen] = useState(false);
  const [all, setAll] = useState(false);
  const show = () => {
    setOpen(!open);
    if (texts) return;
    // An added file was nothing before; a removed one is nothing after.
    const side = (s: "old" | "new"): Promise<{ text: string | null; why?: string }> =>
      f.change === (s === "old" ? "added" : "removed")
        ? Promise.resolve({ text: "" }) : api.updateText(row.key, f.path, s);
    Promise.all([side("old"), side("new")])
      .then(([a, b]) => setTexts({ old: a.text, new: b.text, why: a.why ?? b.why }))
      .catch((e) => setTexts({ old: null, new: null, why: String(e?.message ?? e) }));
  };
  return (
    <>
      <span className="mono">{f.path}</span>{" "}
      <span className="quiet">
        {f.change}{f.change === "modified" ? `, ${bytes(f.old_size)} → ${bytes(f.new_size)}`
          : f.change === "added" ? `, ${bytes(f.new_size)}` : ""}
      </span>
      {showable(f) && <> <button onClick={show}>{open ? "hide" : "show changes"}</button></>}
      {open && !texts && <p className="quiet">Reading it…</p>}
      {open && texts && (texts.old == null || texts.new == null
        ? <p className="warn">It cannot be shown: {texts.why}</p>
        : <TextDiff before={texts.old} after={texts.new} all={all} setAll={setAll}
                    beforeLabel={`held, ${short(row.held)}`} afterLabel={`the hub's, ${short(row.hub)}`} />)}
    </>
  );
}

function BucketUpdate({ b }: { b: UpdateBucket }) {
  const [error, setError] = useState<string | null>(null);
  return (
    <div className="update">
      <div className="row updatehead">
        <span><b>{b.name}</b> <span className="mono quiet">{b.source}</span></span>
        <span className="badges"><i>changed</i>{b.approved && <i>approved</i>}</span>
        {!b.approved && (
          <Act className="add" run={() => api.approveUpdate(`bucket:${b.name}`).catch((e) => setError(e.message))}>
            read it afresh</Act>
        )}
      </div>
      <p className="note">Data, not code: what is offered and judged by, read again at its next use.</p>
      {error && <p className="error">{error}</p>}
    </div>
  );
}
