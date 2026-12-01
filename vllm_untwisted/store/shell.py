"""Read `vllm serve` invocations out of the shell scripts they currently live in.

The scripts already contain everything the store wants; it is only in a form nothing can
select. Each file holds one live invocation and several commented-out alternatives, each
introduced by a comment saying what it is for -- "3.00bpw w/turboquant, long context",
"4.00bpw, real tight" -- and grouped under banner comments that say whether the group has
been verified. Those are names and provenance, sitting in a place no tool can reach.

Two decisions worth stating, because both could reasonably go the other way:

**Commented-out invocations are imported too.** They are the alternatives the pile exists
to hold, and dropping them would lose most of the content. They arrive as ordinary
entries, and the store's own rule already puts them where they belong: never started,
therefore a draft.

**`export VAR=value` applies; bare `VAR=value` does not.** In `sh` an assignment on its
own line sets a shell variable *without* exporting it, so it never reaches `vllm`, while
`export` does and so does prefixing it to the command. The distinction is invisible on
sight and the scripts have had it both ways. So an export is folded into every
invocation below it, and a bare assignment is reported instead -- importing it would
quietly change what the configuration does, and dropping it silently would lose a knob
the author meant to set.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from vllm_untwisted.engine.config import EngineConfig, options_from_args

#: A banner comment: a run of #s, used in these scripts to head a group.
BANNER = re.compile(r"^#{4,}\s*(.*)$")
ASSIGNMENT = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


@dataclass
class Imported:
    config: EngineConfig
    description: str
    active: bool
    source: str


@dataclass
class ImportResult:
    configs: list[Imported] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


#: Long enough to stay descriptive, short enough to type and to fit a table.
SLUG_MAX = 48


def _slug(text: str, fallback: str) -> str:
    text = re.sub(r"--?\s*\d+(\.\d+)?\s*t/s.*$", "", text)  # drop "-- 48t/s @ 187K"
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if len(slug) > SLUG_MAX:
        # Cut on a word boundary; a truncated word reads like a typo.
        slug = slug[:SLUG_MAX].rsplit("-", 1)[0]
    return slug or fallback


def _expand(value: str, path: Path, lineno: int, result: ImportResult) -> str:
    """Expand a leading `~`, because sh does and the engine will not.

    Left as a warning as well as an expansion: the result is now specific to whoever ran
    the import, which is a thing to know when a stored configuration moves.
    """
    if value.startswith("~"):
        expanded = str(Path(value).expanduser())
        result.warnings.append(
            f"{path.name}:{lineno}: expanded `{value}` to `{expanded}`; sh would have "
            f"done this and the engine would not.")
        return expanded
    return value


def _resolve_model(model: str, path: Path, lineno: int, result: ImportResult) -> str:
    """Make a local checkpoint absolute; leave a hub id alone.

    The scripts name checkpoints relatively because they are run from the directory the
    checkpoints live in. A stored configuration has no working directory, so a relative
    name that resolved for `sh` resolves to nothing here -- and vLLM's failure for that
    is indistinguishable from a checkpoint that was never downloaded.

    Two ways to tell a local folder from a repository on the hub, used in order:

    1. Is a directory of that name actually beside the script? Decisive, and available
       when the script is being read off a local disk.
    2. Failing that, does the name contain a `/`? A hub id is always `owner/name`, and
       these checkpoint folders are not nested. Used when the script arrived as text
       over the API, where the manager -- in a container -- cannot see the caller's
       filesystem to check. The resolution is then recorded as unverified, because a
       relative *subdirectory* would be misread by this rule.
    """
    if model.startswith(("/", "~", "./", "../")):
        return _expand(model, path, lineno, result)

    candidate = path.parent / model
    if candidate.is_dir():
        result.warnings.append(
            f"{path.name}:{lineno}: resolved `{model}` to `{candidate}`; it is relative "
            f"to the script and a stored configuration has no working directory.")
        return str(candidate)

    if "/" in model:
        return model  # owner/name: a repository on the hub

    if path.parent != Path("."):
        result.warnings.append(
            f"{path.name}:{lineno}: resolved `{model}` to `{candidate}` **unverified** "
            f"-- no such directory is visible from here. Check it before running.")
        return str(candidate)

    result.warnings.append(
        f"{path.name}:{lineno}: `{model}` looks like a local checkpoint but there is "
        f"nothing to resolve it against. It will fail to load unless made absolute.")
    return model


def parse(path: str | Path) -> ImportResult:
    path = Path(path)
    return parse_text(path.read_text(), path)


def parse_text(text: str, path: str | Path) -> ImportResult:
    """Parse already-read script text.

    Split out from `parse` because the API takes contents rather than a path: the manager
    runs in a container and cannot open the caller's files, while parsing must stay in
    one place so the CLI and the frontend cannot disagree about what a script means.
    """
    path = Path(path)
    result = ImportResult()
    banner = ""
    comment = ""
    #: `export`ed variables apply to every invocation after them in the file.
    exported: dict[str, str] = {}
    seen: set[str] = set()

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#!"):
            continue

        if m := BANNER.match(line):
            banner, comment = m.group(1).strip(), ""
            continue

        commented = line.startswith("#")
        body = line.lstrip("#").strip() if commented else line
        if not body:
            continue

        if not commented and body.startswith("unset "):
            result.warnings.append(
                f"{path.name}:{lineno}: `{body}` clears an ambient variable. The store "
                f"has no unset; untwisted controls the base environment instead.")
            continue

        exporting = not commented and body.startswith("export ")
        if exporting:
            body = body.removeprefix("export ").strip()

        try:
            # `comments=True` because sh ends a command at a word starting with `#`, and
            # the scripts use exactly that to switch off a trailing flag in place --
            # `... --enable-expert-parallel #--speculative-config '{...}'`. Without it the
            # disabled flag is imported live, which is the opposite of what the script did.
            tokens = shlex.split(body, comments=True)
        except ValueError:
            if commented:
                comment = body  # an ordinary prose comment that happens to hold a quote
            else:
                result.warnings.append(f"{path.name}:{lineno}: unparsable")
            continue

        # Peel leading NAME=value tokens. This has to happen *after* tokenizing: a
        # command line prefixed with assignments starts with the same text as a bare
        # assignment, and a regex over the whole line cannot tell them apart.
        env: dict[str, str] = {}
        i = 0
        while i < len(tokens) and (m := ASSIGNMENT.match(tokens[i])):
            env[m.group(1)] = _expand(m.group(2), path, lineno, result)
            i += 1
        rest = tokens[i:]

        if not rest:
            # Assignments and nothing else.
            if exporting:
                exported.update(env)
            elif env:
                names = ", ".join(env)
                result.warnings.append(
                    f"{path.name}:{lineno}: `{names}` is assigned without `export`, so "
                    f"sh does not pass it to the engine. Not imported -- add `export`, "
                    f"or prefix it to the command, if it was meant to apply.")
            elif commented:
                comment = body
            continue

        if rest[:2] != ["vllm", "serve"]:
            if commented:
                comment = body  # an ordinary comment; the next invocation's name
            continue

        if len(rest) < 3:
            result.warnings.append(f"{path.name}:{lineno}: no model argument")
            continue

        model = _resolve_model(rest[2], path, lineno, result)
        args = [_expand(a, path, lineno, result) for a in rest[3:]]
        env = {**exported, **env}  # a prefix on the command line wins

        # --port belongs to the supervisor: a stored config that pins one cannot run twice.
        if "--port" in args:
            j = args.index("--port")
            del args[j : j + 2]
            result.warnings.append(
                f"{path.name}:{lineno}: dropped --port; the supervisor assigns it")

        try:
            options = {"model": model, **options_from_args(args)}
        except ValueError as exc:
            result.warnings.append(f"{path.name}:{lineno}: not imported: {exc}")
            continue

        name = _slug(comment, f"{path.stem}-{lineno}")
        while name in seen:
            name = f"{name}-{lineno}"
        seen.add(name)

        description = " | ".join(filter(None, [
            comment, f"section: {banner}" if banner else "",
            "commented out in source" if commented else "active in source",
            f"from {path.name}:{lineno}",
        ]))
        result.configs.append(Imported(
            config=EngineConfig(name=name, options=options, env=env),
            description=description, active=not commented, source=f"{path}:{lineno}",
        ))
        comment = ""

    return result
