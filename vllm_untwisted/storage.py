"""What the Hugging Face cache holds, and taking it out again.

The hub cache keeps each file once, as a blob, and each revision a snapshot -- a directory
of links into the blobs -- with a branch's name, where one was asked for by name, in `refs/`
pointing at its commit. A blob may itself be a link: newer hubs keep large files once for
the whole cache, in a store every repo links into. So a file is what its links resolve to,
and a revision's own cost is the files nothing outside it resolves to -- in its repo or any
other -- and taking it out frees those and no more (as the plugin's `tools/hfcache prune`
reckons it).

Only snapshots with weights in them are listed: reading a checkpoint's facts, its card or an
adapter's config leaves snapshots of a few small files, which are the catalogue's business
and cost nothing worth a line. Snapshots holding the same weights -- a branch whose commit
moved on a README -- are one download. A download stopped part way leaves `.incomplete`
blobs, said per repo. Read directly rather than through `huggingface_hub`, which is the
engine's environment's and not the manager's.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

#: Files that make a snapshot a download of weights, not a read of its metadata.
WEIGHTS = (".safetensors", ".gguf", ".bin", ".pt", ".pth")


@dataclass
class Revision:
    """One download of weights: a snapshot, with any others holding the same weights."""
    commit: str
    #: Every snapshot of these weights, `commit` among them.
    commits: list[str] = field(default_factory=list)
    #: Branch names pointing at them, where asked for by name.
    names: list[str] = field(default_factory=list)
    files: int = 0
    #: Everything it links to, and what nothing else does: what taking it out frees.
    bytes: int = 0
    own_bytes: int = 0
    #: When its files were put there: the newest link, as the hub made it.
    downloaded_at: float = 0.0

    def to_doc(self) -> dict:
        return {"commit": self.commit, "commits": self.commits, "names": self.names,
                "files": self.files, "bytes": self.bytes, "own_bytes": self.own_bytes,
                "downloaded_at": self.downloaded_at}


@dataclass
class Repo:
    kind: str           # model, dataset or space, as the cache names its directory
    repo: str
    revisions: list[Revision] = field(default_factory=list)
    #: All it holds, and what downloads stopped part way left.
    bytes: int = 0
    incomplete_bytes: int = 0

    def to_doc(self) -> dict:
        return {"kind": self.kind, "repo": self.repo, "bytes": self.bytes,
                "incomplete_bytes": self.incomplete_bytes,
                "revisions": [r.to_doc() for r in self.revisions]}


def _dir_name(kind: str, repo: str) -> str:
    return f"{kind}s--{repo.replace('/', '--')}"


def _files(snap: Path) -> list[Path]:
    return [f for f in snap.rglob("*") if f.is_symlink() or f.is_file()]


@dataclass
class _Cache:
    """The whole cache, once: every snapshot's files, by what they resolve to."""
    roots: dict[tuple[str, str], Path] = field(default_factory=dict)
    #: (kind, repo, commit) -> the real files its links resolve to.
    links: dict[tuple[str, str, str], set[str]] = field(default_factory=dict)
    stamps: dict[tuple[str, str, str], float] = field(default_factory=dict)
    weights: dict[tuple[str, str, str], frozenset[str]] = field(default_factory=dict)
    sizes: dict[str, int] = field(default_factory=dict)

    def size(self, real: str) -> int:
        if real not in self.sizes:
            try:
                self.sizes[real] = os.stat(real).st_size
            except OSError:
                self.sizes[real] = 0
        return self.sizes[real]


def _read(cache: Path) -> _Cache:
    c = _Cache()
    if not cache.is_dir():
        return c
    for root in sorted(cache.iterdir()):
        if not root.is_dir() or "s--" not in root.name:
            continue
        kind, _, rest = root.name.partition("s--")
        key = (kind, rest.replace("--", "/"))
        c.roots[key] = root
        snaps = root / "snapshots"
        for snap in sorted(snaps.iterdir()) if snaps.is_dir() else []:
            if not snap.is_dir():
                continue
            k = (*key, snap.name)
            files = _files(snap)
            c.links[k] = {os.path.realpath(f) for f in files}
            c.stamps[k] = max((f.lstat().st_mtime for f in files), default=0.0)
            c.weights[k] = frozenset(os.path.realpath(f) for f in files
                                     if f.name.endswith(WEIGHTS))
    return c


def scan(cache: Path) -> list[Repo]:
    """Every repo in the cache with a snapshot of weights, largest first."""
    c = _read(cache)
    out = []
    for (kind, name), root in c.roots.items():
        repo = Repo(kind, name)
        blobs = root / "blobs"
        held = set()
        for b in blobs.iterdir() if blobs.is_dir() else []:
            if b.name.endswith(".incomplete"):
                repo.incomplete_bytes += b.stat().st_size if b.is_file() else 0
            else:
                held.add(os.path.realpath(b))
        repo.bytes = sum(c.size(r) for r in held)
        names: dict[str, list[str]] = {}
        refs = root / "refs"
        for ref in refs.rglob("*") if refs.is_dir() else []:
            if ref.is_file():
                names.setdefault(ref.read_text().strip(), []).append(str(ref.relative_to(refs)))
        groups: dict[frozenset[str], list[str]] = {}
        for (k, n, commit), w in c.weights.items():
            if (k, n) == (kind, name) and w:
                groups.setdefault(w, []).append(commit)
        for commits in groups.values():
            # Named by a branch where one points at it, else by its newest.
            commits.sort(key=lambda x: (not names.get(x), -c.stamps[(kind, name, x)]))
            mine = set().union(*(c.links[(kind, name, x)] for x in commits))
            others = set().union(*(v for k, v in c.links.items()
                                   if not (k[:2] == (kind, name) and k[2] in commits)))
            repo.revisions.append(Revision(
                commits[0], commits, sorted({n for x in commits for n in names.get(x, [])}),
                len(mine), sum(c.size(r) for r in mine),
                sum(c.size(r) for r in mine - others),
                max(c.stamps[(kind, name, x)] for x in commits)))
        if repo.revisions or repo.incomplete_bytes:
            repo.revisions.sort(key=lambda r: -r.downloaded_at)
            out.append(repo)
    return sorted(out, key=lambda r: -r.bytes)


def remove(cache: Path, kind: str, repo: str, commit: str) -> int:
    """Take a revision out -- its snapshot and any others of the same weights, the refs
    naming them, the repo's blobs only they used, and the files nothing else in the cache
    resolves to; the whole repo, if nothing of it is left. The bytes freed."""
    found = next((r for x in scan(cache) if (x.kind, x.repo) == (kind, repo)
                  for r in x.revisions if commit in r.commits), None)
    if found is None:
        raise KeyError(f"{repo} has no revision {commit!r} in the cache")
    c = _read(cache)
    root = c.roots[(kind, repo)]
    gone = set(found.commits)
    mine = set().union(*(c.links[(kind, repo, x)] for x in gone))
    in_repo = set().union(*(v for k, v in c.links.items()
                            if k[:2] == (kind, repo) and k[2] not in gone))
    anywhere = set().union(*(v for k, v in c.links.items()
                             if not (k[:2] == (kind, repo) and k[2] in gone)))
    freed = sum(c.size(real) for real in mine - anywhere if os.path.isfile(real))
    # The repo's own blob entries -- files, or links into a shared store -- that only the
    # revisions going used.
    blobs = root / "blobs"
    for b in list(blobs.iterdir()) if blobs.is_dir() else []:
        real = os.path.realpath(b)
        if real in mine and real not in in_repo:
            b.unlink()
    # And what they resolve to, where nothing else does.
    for real in mine - anywhere:
        if os.path.isfile(real):
            os.unlink(real)
    for x in gone:
        shutil.rmtree(root / "snapshots" / x)
    refs = root / "refs"
    for ref in list(refs.rglob("*")) if refs.is_dir() else []:
        if ref.is_file() and ref.read_text().strip() in gone:
            ref.unlink()
    for x in gone:
        (root / "trees" / f"{x}.json").unlink(missing_ok=True)
    snaps = root / "snapshots"
    if not (snaps.is_dir() and any(snaps.iterdir())):
        shutil.rmtree(root)
        shutil.rmtree(cache / ".locks" / root.name, ignore_errors=True)
    return freed
