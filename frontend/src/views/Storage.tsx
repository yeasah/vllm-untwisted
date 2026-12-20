// What the hub cache holds (`GET /api/storage`): each repo with weights downloaded, its
// revisions -- how large, what taking one out would free, how long ago it came, and what
// names or runs it -- removable one at a time; and the downloads under way. Snapshots of a
// few small files -- a checkpoint's facts, a card, an adapter's config -- are not listed.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Updates } from "../api/client";
import { useEvents } from "../api/events";
import { Act } from "../components/Act";

interface Rev {
  commit: string; commits: string[]; names: string[]; files: number; bytes: number;
  own_bytes: number; downloaded_at: number; used_by: string[]; running: string[];
  /** Configurations that name it but nothing runs. */
  unlinked?: string[];
}
interface CachedRepo { kind: string; repo: string; bytes: number; incomplete_bytes: number; revisions: Rev[] }
interface Download {
  key: string; repo: string; revision: string; state: string; bytes: number; total: number | null; error: string | null;
  /** Fits or surveys about to start on it: while any are, it is theirs to cancel. */
  waiting: number;
  /** Bytes a second over the last half minute, seconds left at it, and seconds since anything
   * arrived -- or Xet's transfer cache moved: a burst of reassembly is not a stall. */
  rate?: number | null; eta_s?: number | null; stalled_s?: number | null;
  /** Bytes a second received from the network, where the library counts them: less than
   * those written where Xet's transfer is compressed. */
  net_rate?: number | null;
}
/** huggingface_hub's shared blob store: what it holds that no repo links, by the library. */
interface Shared { available: boolean; unreferenced?: number; unreferenced_bytes?: number; error?: string }
interface Broken { lost: { repo: string; link: string }[]; unused: number }
interface Listing {
  cache: string; disk: { total: number; free: number } | null; repos: CachedRepo[]; downloads: Download[];
  shared?: Shared | null; broken?: Broken;
}

const size = (b: number) => (b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)} GiB`
  : b >= 2 ** 20 ? `${Math.round(b / 2 ** 20)} MiB` : `${Math.round(b / 1024)} KiB`);

/** Past this long with nothing arriving, a download is said to have stalled. */
const STALLED_S = 30;

/** "4 min", "1 h 5 min", "40 s". */
export function duration(s: number): string {
  if (s < 90) return `${Math.round(s)} s`;
  const m = Math.round(s / 60);
  return m < 90 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

export function ago(t: number, now = Date.now() / 1000): string {
  const s = Math.max(now - t, 0);
  if (s < 3600) return `${Math.max(Math.round(s / 60), 1)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  const d = Math.round(s / 86400);
  return d < 60 ? `${d} day${d > 1 ? "s" : ""} ago` : `${Math.round(d / 30)} months ago`;
}

export function Storage() {
  const [listing, setListing] = useState<Listing | null>(null);
  const [open, setOpen] = useState<Set<string>>(new Set());
  const [error, setError] = useState<string | null>(null);
  // Repos in the order first shown, largest first: a removal that shrinks one does not move
  // it out from under the pointer; one new since goes after, by size.
  const order = useRef<string[]>([]);
  // Each reading numbered: one asked for earlier and answered later -- a removal's event
  // and its own reload cross on a large cache, each reading the shared store -- is dropped.
  const asked = useRef(0);
  const load = useCallback(() => {
    const n = ++asked.current;
    api.storage().then((l) => {
      if (n !== asked.current) return;
      const listing = l as Listing;
      const keys = listing.repos.map((r) => `${r.kind}:${r.repo}`);
      order.current = [...order.current, ...keys.filter((k) => !order.current.includes(k))];
      const at = (r: CachedRepo) => order.current.indexOf(`${r.kind}:${r.repo}`);
      setListing({ ...listing, repos: [...listing.repos].sort((a, b) => at(a) - at(b)) });
      setError(null);
    }).catch((e) => { if (n === asked.current) setError(e.message); });
  }, []);
  useEffect(load, [load]);
  useEvents("storage.changed", load);
  useEvents("download.done", load);
  useEvents("download.progress", ({ data }) => setListing((l) => l && {
    ...l, downloads: [...l.downloads.filter((d) => d.key !== data.key), data as unknown as Download],
  }));

  if (error) return <p className="error">{error}</p>;
  if (!listing) return <p className="quiet">Reading the cache…</p>;
  const total = listing.repos.reduce((a, r) => a + r.bytes, 0);
  const running = listing.downloads.filter((d) => d.state === "running" || d.state === "paused");
  const toggle = (key: string) => setOpen((o) => {
    const n = new Set(o);
    if (n.has(key)) n.delete(key); else n.add(key);
    return n;
  });
  return (
    <div className="storage">
      <section className="card">
        <h2>The model cache</h2>
        <p className="quiet">
          {size(total)} of weights in {listing.repos.length} repos, at <span className="mono">{listing.cache}</span>
          {listing.disk && ` · ${size(listing.disk.free)} free of ${size(listing.disk.total)} on its disk`}.
          A file several revisions share is counted once; what taking one out frees is only what nothing
          else uses.
        </p>
        <SharedStore shared={listing.shared} broken={listing.broken} onCleaned={load} />
        <UpdatesCheck />
        {running.map((d) => (
          <div key={d.key} className="row">
            <span className="mono">{d.key}</span>
            <div className="bar"><div style={{ width: `${d.total ? (100 * d.bytes) / d.total : 0}%` }} /></div>
            <span className="quiet">{size(d.bytes)}{d.total ? ` of ${size(d.total)}` : ""}
              {d.state === "paused" ? " · paused"
                : (d.stalled_s ?? 0) >= STALLED_S ? <span className="warn"> · nothing arrived for {duration(d.stalled_s!)}</span>
                : d.rate ? ` · ${size(d.rate)}/s${d.eta_s != null ? `, about ${duration(d.eta_s)} left` : ""}` : ""}</span>
            {d.state === "paused" ? (
              <Act className="add" title="carry on from what it fetched"
                   run={() => api.download(d.repo, d.revision).then(load).catch((e) => setError(e.message))}>
                resume</Act>
            ) : (
              <Act className="add" disabled={d.waiting > 0}
                   title={d.waiting ? "a fit or survey is waiting on it" : "stop it for now; what it fetched stays, to resume from"}
                   run={() => api.pauseDownload(d.repo, d.revision).catch((e) => setError(e.message))}>
                pause</Act>
            )}
            <Act className="add" disabled={d.waiting > 0}
                 title={d.waiting ? "a fit or survey is waiting on it: cancel that instead"
                   : "stop it; what it fetched stays, and a later download carries on from it"}
                 run={() => api.cancelDownload(d.repo, d.revision).catch((e) => setError(e.message))}>
              cancel</Act>
          </div>
        ))}
      </section>
      {listing.repos.map((r) => {
        const key = `${r.kind}:${r.repo}`;
        return (
          <section key={key} className="card">
            <h2 className="expander" onClick={() => toggle(key)}>
              <span className="chevron">{open.has(key) ? "▾" : "▸"}</span>
              <span className="mono">{r.repo}</span>
              <span className="quiet"> {size(r.bytes)} · {r.revisions.length} revision{r.revisions.length === 1 ? "" : "s"}
                {r.kind !== "model" ? ` · ${r.kind}` : ""}
                {r.incomplete_bytes ? ` · ${size(r.incomplete_bytes)} of downloads stopped part way` : ""}</span>
            </h2>
            {r.incomplete_bytes > 0 && (
              <p className="quiet">
                {size(r.incomplete_bytes)} left by downloads stopped part way.{" "}
                <Act className="add" title="take them out: a download of this repo later fetches again what they held"
                     run={() => api.clearIncomplete(r.kind, r.repo).then(load).catch((e) => setError(e.message))}>
                  clear them</Act>
              </p>
            )}
            {open.has(key) && (
              <table className="revs">
                <thead><tr><th>revision</th><th>size</th><th>frees</th><th>came</th><th>used by</th><th /></tr></thead>
                <tbody>
                  {r.revisions.map((v) => <RevRow key={v.commit} repo={r} rev={v} onRemoved={load} />)}
                </tbody>
              </table>
            )}
          </section>
        );
      })}
    </div>
  );
}

/** What is in use -- each revision a configuration that runs reads, the LoRA index, the eval
 * sets -- checked against the hub on asking, and what has changed taken on asking: a revision
 * downloaded again and the fits on it marked for refit. Nothing is fetched by the check. */
function UpdatesCheck() {
  const [found, setFound] = useState<Updates | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.updates().then(setFound).catch(() => {}); }, []);
  useEvents("updates.changed", ({ data }) => setFound(data as unknown as Updates));
  if (!found) return null;
  const moved = found.revisions.filter((r) => r.changed.length);
  const failed = found.revisions.filter((r) => r.error);
  const buckets = found.buckets.filter((b) => b.changed);
  const checking = found.state === "checking";
  return (
    <div className="updates">
      <p className="quiet">
        {found.state === "never" ? "What is in use has not been checked against the hub."
          : checking ? `Checking what is in use against the hub: ${found.revisions.length} of ${found.of ?? "?"}…`
          : found.state === "applied" ? "The updates found were taken: downloads below, and the fits on them want a refit."
          : moved.length || buckets.length
            ? `${moved.length} revision${moved.length === 1 ? "" : "s"} in use changed upstream`
              + (buckets.length ? `, and the ${buckets.map((b) => b.name).join(" and ")}` : "") + "."
            : `Everything in use is as the hub has it${found.checked_at ? `, as of ${ago(found.checked_at)}` : ""}.`}{" "}
        <Act className="add" disabled={checking}
             run={() => api.checkUpdates().then(setFound).catch((e) => setError(e.message))}>check for updates</Act>
        {found.state === "done" && (moved.length > 0 || buckets.length > 0) && (
          <> <Act className="add" title="download what changed again, and mark the fits on it for refit"
                  run={() => api.applyUpdates().catch((e) => setError(e.message))}>update them</Act></>
        )}
      </p>
      {found.state !== "never" && moved.map((r) => (
        <p key={`${r.repo}@${r.revision}`} className="note" title={r.changed.join("\n")}>
          <span className="mono">{r.repo}@{r.revision}</span>: {r.changed.length} file{r.changed.length === 1 ? "" : "s"} changed
          -- used by {r.used_by.join(", ")}
        </p>
      ))}
      {failed.map((r) => (
        <p key={`e-${r.repo}@${r.revision}`} className="warn">
          <span className="mono">{r.repo}@{r.revision}</span> could not be checked: {r.error}
        </p>
      ))}
      {found.buckets.filter((b) => b.error).map((b) => (
        <p key={b.name} className="warn">The {b.name} could not be checked: {b.error}</p>
      ))}
      {error && <p className="error">{error}</p>}
    </div>
  );
}

/** The shared blob store and links into it that lead nowhere: said, and cleared on asking --
 * payloads by the library's own sweep, links only where no snapshot names them. */
function SharedStore({ shared, broken, onCleaned }: { shared?: Shared | null; broken?: Broken; onCleaned: () => void }) {
  const [error, setError] = useState<string | null>(null);
  const litter = (shared?.unreferenced ?? 0) + (broken?.unused ?? 0);
  if (!shared && !broken?.lost.length && !broken?.unused) return null;
  return (
    <div className="sharedstore">
      {shared && !shared.available && (
        <p className="warn">The engine's huggingface_hub cannot manage the shared blob store{shared.error ? ` (${shared.error})` : ""}:
          payloads a removal leaves are kept, not collected.</p>
      )}
      {shared?.available && (
        <p className="quiet">
          Shared blob store: {shared.unreferenced
            ? `${shared.unreferenced} payload${shared.unreferenced > 1 ? "s" : ""} (${size(shared.unreferenced_bytes ?? 0)}) no repo links`
            : "nothing unreferenced"}
          {broken?.unused ? ` · ${broken.unused} link${broken.unused > 1 ? "s" : ""} to payloads gone, unused` : ""}
          {litter > 0 && <> <Act className="add" run={() => api.cleanStorage().then(onCleaned).catch((e) => setError(e.message))}>clean up</Act></>}
        </p>
      )}
      {broken && broken.lost.length > 0 && (
        <p className="warn" title={broken.lost.map((l) => `${l.repo}: ${l.link}`).join("\n")}>
          {broken.lost.length} file{broken.lost.length > 1 ? "s" : ""} lost from {[...new Set(broken.lost.map((l) => l.repo))].join(", ")}:
          their snapshot names a payload no longer there. Downloading the revision again restores it.
        </p>
      )}
      {error && <p className="error">{error}</p>}
    </div>
  );
}

function RevRow({ repo, rev, onRemoved }: { repo: CachedRepo; rev: Rev; onRemoved: () => void }) {
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const remove = () => api.removeStorage(repo.kind, repo.repo, rev.commit)
    .then((r) => { setAsking(false); if (r?.note) setError(r.note); onRemoved(); })
    .catch((e) => setError(e.message));
  return (
    <tr>
      <td title={rev.commits.join("\n")}>
        <span className="mono">{rev.names.join(", ") || rev.commit.slice(0, 12)}</span>
        {rev.commits.length > 1 && <span className="quiet"> ({rev.commits.length} snapshots)</span>}
      </td>
      <td>{size(rev.bytes)}</td>
      <td>{size(rev.own_bytes)}</td>
      <td>{ago(rev.downloaded_at)}</td>
      <td>{rev.running.length ? <b>running</b> : rev.used_by.join(", ") || <span className="quiet">nothing</span>}
        {rev.unlinked?.length ? <span className="quiet" title="saved configurations that name it, which no model runs">
          {" "}(named by {rev.unlinked.join(", ")}, unlinked)</span> : null}</td>
      <td>
        {error && <span className="error">{error} </span>}
        {!asking ? (
          <button className="add" disabled={rev.running.length > 0}
                  title={rev.running.length ? "an engine runs it: stop it first" : "take it out of the cache"}
                  onClick={() => setAsking(true)}>remove</button>
        ) : (
          <span className="confirm">
            free {size(rev.own_bytes)}{rev.used_by.length ? `; ${rev.used_by.join(", ")} would download it again` : ""}?
            <Act run={remove}>remove</Act>
            <button onClick={() => { setAsking(false); setError(null); }}>cancel</button>
          </span>
        )}
      </td>
    </tr>
  );
}
