"""Named configurations, and the evidence that they work.

Replaces a directory of shell scripts whose alternatives live in comments. The point is
not storage -- a directory of files stores fine -- it is that a comment cannot say
whether it ever worked, on what, or when, so a pile of them rots silently. Here every
entry carries where it came from and what happened when it ran.

Two shapes in one store, as `docs/design.md` sets out:

- **Configurations** are few, sometimes hand-written, and change slowly.
- **Runs** are many, always machine-written, and only accumulate.

They are one object conceptually and two tables practically, and it is the second that
eventually justifies a database at all.

Identity is an opaque id, not the name. Runs and derived configurations reference a
configuration for as long as it exists, and a collection large enough to be worth having
is one whose names get revised. A name is a unique handle, and a mutable one.

The document is JSON in a column with a few things promoted beside it for querying, so
the shape can change without a migration for every field. Migrations then cost something
only when a field is promoted, which is the point at which one is warranted anyway.
"""

from __future__ import annotations

import functools
import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from vllm_untwisted.engine.config import EngineConfig
from vllm_untwisted.requirements import LEGACY_KV, Requirements
from vllm_untwisted.requirements import check as check_requirements
from vllm_untwisted.store import ids
from vllm_untwisted.engine.session import Recorded

#: 3: a configuration's document holds vLLM's config map (`options`), not an argv list.
#: 4: kind-prefixed ids; `note` is `description`; slots, intents, handles, settings.
SCHEMA_VERSION = 4

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS configs (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE,
    doc          TEXT NOT NULL,
    origin       TEXT NOT NULL,
    derived_by   TEXT,
    derived_from TEXT REFERENCES configs(id) ON DELETE SET NULL,
    description  TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id              TEXT PRIMARY KEY,
    config_id       TEXT NOT NULL REFERENCES configs(id) ON DELETE CASCADE,
    started_at      TEXT NOT NULL,
    outcome         TEXT NOT NULL,
    failure_kind    TEXT,
    failure_summary TEXT,
    startup_seconds REAL,
    compile_state   TEXT,
    -- Whether the start ever became healthy, kept apart from `outcome`, which says how
    -- the run *ended*. Deriving "has this ever worked" from the outcome would make a
    -- clean stop indistinguishable from a start that never came up: a normal lifecycle
    -- ends `stopped`, and every configuration would revert to a draft on shutdown.
    became_ready    INTEGER NOT NULL DEFAULT 0,
    facts           TEXT NOT NULL,
    fingerprint     TEXT NOT NULL,
    -- The slot it ran in. Null for the whole-box slot a store with none defined uses.
    slot_id         TEXT
);
CREATE INDEX IF NOT EXISTS runs_by_config ON runs (config_id, started_at DESC);
CREATE INDEX IF NOT EXISTS runs_by_outcome ON runs (config_id, outcome);
-- A slot: a fixed budget of named GPUs and VRAM per card (docs/design/engines.md, "Slots are
-- fixed budgets"). The doc holds {"gpus": [...], "vram_gib": n}.
CREATE TABLE IF NOT EXISTS slots (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    description TEXT,
    doc         TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
-- An intent: what someone wants, and the client handle that names it. Minimal for now:
-- the configuration it runs, and its idle policy. The catalogue and modes extend it.
CREATE TABLE IF NOT EXISTS intents (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    handle      TEXT NOT NULL,
    -- Unique with case ignored; matching stays exact (store/ids.py).
    handle_key  TEXT NOT NULL UNIQUE,
    description TEXT,
    doc         TEXT NOT NULL,
    origin      TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
-- Handles an intent no longer goes by: retired (refused, naming the replacement) or kept
-- as an alias (still resolves). Reusing one for something else removes the row.
CREATE TABLE IF NOT EXISTS former_handles (
    handle_key  TEXT PRIMARY KEY,
    handle      TEXT NOT NULL,
    intent_id   TEXT NOT NULL REFERENCES intents(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL CHECK (kind IN ('retired', 'alias')),
    replaced_at TEXT NOT NULL
);
-- The catalogue: what is known about base models and what someone recommends for them
-- (docs/design/catalogue.md, "Three layers"). One row per entry; a base model's quants, LoRAs,
-- templates, sampling configurations and modes have it as `parent` ('' for a model).
-- Shipped entries are matched on reload by natural key -- kind, parent, name -- and are
-- read-only; one that leaves the shipped file is withdrawn, never deleted, since intents
-- may still point at it.
CREATE TABLE IF NOT EXISTS catalogue (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    parent      TEXT NOT NULL DEFAULT '',
    name        TEXT NOT NULL,
    description TEXT,
    doc         TEXT NOT NULL,
    origin      TEXT NOT NULL,
    withdrawn   INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    UNIQUE (kind, parent, name)
);
-- What each catalogue template entry is pinned to: the revision and path it was read at,
-- and a hash of what was read. Not the text, which is the hub's and lives in its cache
-- (templates.py). A first table here held the text; it is dropped.
DROP TABLE IF EXISTS templates;
CREATE TABLE IF NOT EXISTS template_pins (
    entry_id   TEXT PRIMARY KEY,
    revision   TEXT,
    path       TEXT,
    sha256     TEXT NOT NULL,
    pinned_at  TEXT NOT NULL
);
-- The commit each branch of a repo in use is held to (pins.py): what an engine reads, and
-- what a download fetches, until someone approves another. The hub's branches move whenever
-- their publisher pushes; this does not.
CREATE TABLE IF NOT EXISTS ref_pins (
    repo       TEXT NOT NULL,
    ref        TEXT NOT NULL,
    commit_id  TEXT NOT NULL,
    pinned_at  TEXT NOT NULL,
    PRIMARY KEY (repo, ref)
);
-- A cache of model facts (facts.py): what a checkpoint's own files say, read through the
-- plugin's tools. Never a source -- recomputable at any time, and stale when the commit or
-- the plugin that judged it changes.
CREATE TABLE IF NOT EXISTS model_facts (
    repo        TEXT NOT NULL,
    revision    TEXT NOT NULL,
    plugin      TEXT,
    facts       TEXT NOT NULL,
    computed_at TEXT NOT NULL,
    PRIMARY KEY (repo, revision)
);
-- A cache of what a configuration renders at each reasoning effort (efforts.py), by
-- everything the answer depends on (`efforts.key`). Never a source, like model facts.
CREATE TABLE IF NOT EXISTS effort_probes (
    key         TEXT PRIMARY KEY,
    result      TEXT NOT NULL,
    computed_at TEXT NOT NULL
);
-- What fitting an intent to a slot found (fit.py): the configuration that held when it was
-- started there, or none if nothing did. One row per intent and slot ('' for the whole
-- box); a refit replaces it. The doc holds the requirements and software it was measured
-- against, what was measured, and every attempt. Gone with the configuration: a fit
-- without the configuration it found is nothing.
CREATE TABLE IF NOT EXISTS fits (
    intent_id  TEXT NOT NULL REFERENCES intents(id) ON DELETE CASCADE,
    slot_id    TEXT NOT NULL,
    config_id  TEXT REFERENCES configs(id) ON DELETE CASCADE,
    tier       INTEGER NOT NULL,
    doc        TEXT NOT NULL,
    fitted_at  TEXT NOT NULL,
    PRIMARY KEY (intent_id, slot_id)
);
-- What has been measured about this box, by key -- `link:gpu0`, `disk:dev2065` -- as JSON:
-- observed facts for the system-knowledge layer to come (docs/design/knowledge.md, "System
-- knowledge"), kept until re-measured.
-- The box's GPUs as devices, by UUID: what each is, where it was last seen, and how much
-- of it the person counts as the appliance's to share out -- its total, unless they say.
CREATE TABLE IF NOT EXISTS devices (
    uuid        TEXT PRIMARY KEY,
    doc         TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS observations (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    observed_at TEXT NOT NULL
);
-- Accounts for the management interface (auth.py): a name, and scrypt's hash of a password.
CREATE TABLE IF NOT EXISTS users (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password      TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    last_login_at TEXT
);
-- A browser's login: the SHA-256 of its cookie's token, never the token.
CREATE TABLE IF NOT EXISTS sessions (
    digest     TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    created_at TEXT NOT NULL,
    seen_at    TEXT NOT NULL
);
-- API keys: `serve` for the router, `manage` for the management API on an account's
-- behalf (the CLI with --url). The SHA-256 of the key, and its first characters to tell
-- it by. `models`: intent ids it may use, or NULL for every one; `extras`: endpoints
-- beyond the OpenAI ones.
CREATE TABLE IF NOT EXISTS api_keys (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    shown        TEXT NOT NULL,
    digest       TEXT NOT NULL UNIQUE,
    scope        TEXT NOT NULL,
    user_id      TEXT,
    enabled      INTEGER NOT NULL,
    models       TEXT,
    extras       TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    last_used_at TEXT
);
-- Box-wide policy, one JSON value per key.
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
-- Secrets the appliance uses -- a Hugging Face token -- kept apart from settings and
-- observations, which the API returns whole: nothing lists this table.
CREATE TABLE IF NOT EXISTS secrets (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
-- Engines that may still be running, written down the moment each is spawned and removed
-- once it is stopped. What a manager starting after a crash reaps by, because nothing in
-- a running engine can be relied on to identify it from outside (engine/session.py).
CREATE TABLE IF NOT EXISTS engine_sessions (
    sid          INTEGER NOT NULL,
    leader_start INTEGER NOT NULL,
    boot         TEXT NOT NULL,
    recorded_at  TEXT NOT NULL,
    PRIMARY KEY (sid, leader_start, boot)
);
"""

#: A configuration that has never started successfully. Most of the cure for the rot the
#: shell scripts have: a commented-out invocation and a working one look identical.
DRAFT = "draft"
#: Has started at least once.
KNOWN_GOOD = "known-good"
#: Has started before, and its most recent start failed.
REGRESSED = "regressed"


def _locked(fn):
    """Hold the store's lock for the whole call.

    The API's sync handlers run in a threadpool and sqlite3 connections are thread-affine,
    so the connection is shared with `check_same_thread=False` and serialized here. Whole
    methods rather than statements, because several of these read and then write.
    """
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)
    return wrapper


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class RunRecord:
    id: str
    config_id: str
    started_at: str
    outcome: str
    failure_kind: str | None
    failure_summary: str | None
    startup_seconds: float | None
    compile_state: str | None
    #: The start reached a healthy engine, whatever happened to it afterwards.
    became_ready: bool
    facts: dict[str, str]
    #: What the run happened on -- box and software versions. Opaque here on purpose:
    #: which fields belong in it is a fit question, and putting the policy in the schema
    #: would freeze an answer this project has not finished arguing about.
    fingerprint: dict[str, str]
    slot_id: str | None = None


@dataclass(frozen=True, slots=True)
class Slot:
    """A fixed budget: these GPUs, this much VRAM on each. What a configuration is fitted
    against, and what an engine runs in -- as many engines as the cards hold.

    Defined as a share of some cards, named by UUID (`devices`, `share`), it is resolved
    against the cards present to `gpus` (today's indices) and `vram_gib` (the share of each
    card's space) by the manager; one defined the old way names indices and GiB directly."""
    id: str
    name: str
    gpus: tuple[int, ...]
    vram_gib: float
    description: str | None = None
    devices: tuple[str, ...] = ()
    share: float | None = None
    #: Why it cannot be used now -- a card it names is not here -- or None.
    unusable: str | None = None
    #: An engine of it takes any one of its cards, not all of them: one slot of single-card
    #: engines over several like cards, fitted once (`placement.instances`).
    any_of: bool = False


@dataclass(frozen=True, slots=True)
class ModeLink:
    """A mode an intent exposes, and the part of the client's model that names it -- kept
    here, not read from the catalogue, so a catalogue rename never changes what a client
    sends (`docs/design/identity.md`, "Client handles are the contract")."""
    mode_id: str
    #: The text after the colon in `handle:mode`.
    as_: str


@dataclass(frozen=True, slots=True)
class Intent:
    id: str
    name: str
    #: What a client sends as its model. Owned here, never derived from the name.
    handle: str
    #: A configuration linked by hand, which it runs instead of its fits, wherever it fits
    #: (`Manager.runnables`). None to run its fits.
    configuration_id: str | None
    description: str | None
    #: Minutes of no requests before the engine is stopped; None for the box default,
    #: 0 to never release.
    idle_release_minutes: float | None
    origin: str
    #: The catalogue's base model this runs, which its modes must belong to.
    model_id: str | None = None
    modes: tuple[ModeLink, ...] = ()
    #: What it needs, to be rendered from (`requirements.py`).
    requirements: Requirements | None = None
    #: The longest reply a harness is told to expect (`/model/info`), as `share` of the
    #: context and at most `cap` tokens -- either None, or the whole None, for the box's.
    output: dict | None = None

    def mode(self, part: str) -> ModeLink | None:
        return next((m for m in self.modes if m.as_ == part), None)


@dataclass(frozen=True, slots=True)
class Fit:
    """What fitting an intent to a slot found."""
    intent_id: str
    #: '' for the whole box.
    slot_id: str
    #: The configuration that held, or None if nothing did.
    config_id: str | None
    #: 2: started and measured. 3 will be: served at depth.
    tier: int
    doc: dict
    fitted_at: str


@dataclass(frozen=True, slots=True)
class CatalogueEntry:
    id: str
    #: model, quant, lora, chat_template, sampling or mode.
    kind: str
    #: The base model's id, or '' for a base model.
    parent: str
    name: str
    description: str | None
    doc: dict
    origin: str
    withdrawn: bool


@dataclass(frozen=True, slots=True)
class Resolved:
    """What a client's model resolved to, and how. A retired handle resolves only so the
    refusal can name what replaced it."""
    intent: Intent
    via: str  # "handle", "alias", or "retired"
    #: The mode named after the colon, if any.
    mode: ModeLink | None = None


#: Box-wide policy and its defaults. `on_demand`: start an intent's engine when a request
#: names it. `switch_idle_minutes`: how long an engine must have been idle before a request
#: for something else may stop it. `idle_release_minutes`: stop an engine nobody has used
#: for this long (0 never).
SETTINGS_DEFAULTS: dict[str, object] = {
    "on_demand": True,
    "switch_idle_minutes": 5.0,
    "idle_release_minutes": 30.0,
    # Where quality eval sets come from (evals.py): a repo on the hub laid out as
    # yeasah/exl3-evals is, or -- for developing one -- a local directory laid out the same,
    # which is read instead when set. An empty repo for none.
    "evals_repo": "yeasah/exl3-evals",
    "evals_dir": "",
    # Where the index of LoRAs published for each base model comes from (hub_index.py): a
    # bucket on the hub, or -- for developing the scanner -- a local tree laid out the same
    # (its work/models), read instead when set. An empty bucket for none.
    "loras_bucket": "yeasah/untwisted-catalog-metadata",
    "loras_dir": "",
    # Whether the router asks for an API key. Off only for a box nobody else can reach:
    # the interface says so while it is.
    "router_requires_key": True,
    # The intent kept running whenever a slot that holds it is free (`keep_default`),
    # on standby until asked for: its id, or empty for none.
    "default_intent": "",
    # Which of an intent's free slots it starts in: "best", the fit that does best by its
    # priorities -- the most capable model when it can be had -- or "smallest", the least
    # resources, leaving the most room for other models at once.
    "placement": "best",
    # What `/v1/models` says owns each model. Some clients only probe a server whose
    # models a known engine owns -- opencode takes "vllm" or "lmstudio", nothing else
    # (found by the user, 2026-12-08) -- so it can be said as one of those.
    "models_owned_by": "untwisted",
    # The longest reply a harness is told to expect (`/model/info`'s `max_output_tokens`):
    # this share of an intent's context, and never more than the cap. vLLM has no limit of
    # its own short of the context; a harness given none guesses, and one given the whole
    # context reserves it all for the reply. An intent can say otherwise (`Intent.output`).
    "output_share": 0.25,
    "output_cap": 32768,
}

def check_output(output: dict | None) -> dict | None:
    """An output budget as given (`Intent.output`, the `output_*` settings): a share of
    the context above 0 and below 1, a cap of at least one token -- either left out for
    the box's. Nothing given is None."""
    if not output:
        return None
    unknown = set(output) - {"share", "cap"}
    if unknown:
        raise ValueError(f"an output budget is a share and a cap, not {', '.join(unknown)}")
    share, cap = output.get("share"), output.get("cap")
    if share is not None and (isinstance(share, bool) or not isinstance(share, (int, float))
                              or not 0 < share < 1):
        raise ValueError("the output share is a fraction of the context, above 0 and below 1")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1):
        raise ValueError("the output cap is a number of tokens, at least 1")
    kept = {k: v for k, v in (("share", share), ("cap", cap)) if v is not None}
    return kept or None


#: What a router key may reach beyond the OpenAI endpoints (`router.py`).
KEY_EXTRAS = ("metrics",)
#: A login lasts this long past its last use.
SESSION_DAYS = 14
#: A key's last use is written at most this often: a key in steady use is a write a request
#: otherwise.
KEY_USE_EVERY_S = 60


@dataclass(frozen=True, slots=True)
class User:
    id: str
    name: str
    created_at: str
    last_login_at: str | None


@dataclass(frozen=True, slots=True)
class ApiKey:
    id: str
    name: str
    shown: str
    scope: str                       # "serve" or "manage"
    user_id: str | None
    enabled: bool
    #: Intent ids it may use; None for every one.
    models: tuple[str, ...] | None
    extras: tuple[str, ...]
    created_at: str
    last_used_at: str | None


@dataclass(frozen=True, slots=True)
class ConfigEntry:
    id: str
    name: str
    config: EngineConfig
    origin: str
    derived_by: str | None
    derived_from: str | None
    description: str | None
    created_at: str
    updated_at: str
    status: str
    run_count: int
    last_run: RunRecord | None

    @property
    def is_draft(self) -> bool:
        return self.status == DRAFT


def _check_share(devices: list[str], share: float) -> None:
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("a slot is a share of one or more distinct cards")
    if not 0 < share <= 1:
        raise ValueError(f"a slot's share of its cards is above 0 and at most 1, not {share}")


class Store:
    """A configuration store on SQLite.

    Synchronous, and safe to call from more than one thread. One connection guarded by a
    lock rather than a pool: the queries are small enough that serializing them costs
    nothing worth measuring, and WAL keeps a reader from blocking a writer on disk. A
    pool would also break `:memory:`, where each connection is a separate database.
    """

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        if self.path != ":memory:":
            # Survive a crash mid-write, which is the whole reason this is not a file.
            self.db.execute("PRAGMA journal_mode = WAL")
        existing = self.db.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone() if self._has_meta() else None
        if existing is not None and int(existing["value"]) != SCHEMA_VERSION:
            # Nothing is shipped yet, so there is no migration path and pretending
            # otherwise would corrupt quietly. Say so instead.
            raise RuntimeError(
                f"{self.path} uses store schema v{existing['value']}, this build expects "
                f"v{SCHEMA_VERSION}. No migration exists yet -- move it aside and "
                f"re-import."
            )
        self.db.executescript(SCHEMA)
        self.db.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        # A mode made from the hub index once bound its adapter's template as a matter of
        # course; now only when someone chooses to run that publisher's template
        # (`set_hub_template`). One bound before that choice existed is let go.
        self.db.execute(
            "UPDATE catalogue SET doc = json_remove(doc, '$.chat_template')"
            " WHERE kind = 'mode' AND origin = 'hub'"
            " AND json_extract(doc, '$.chat_template') IS NOT NULL"
            " AND json_extract(doc, '$.template_opt_in') IS NULL")
        self._rename_kv(LEGACY_KV)
        self.db.commit()

    #: Where a KV type is named by what someone chose or a fit found: a kept configuration,
    #: an intent, a fit's points and attempts, and what was learned of a type. A run's record
    #: stays as it ran.
    KV_NAMED = (("configs", "doc"), ("configs", "description"), ("intents", "doc"),
                ("fits", "doc"), ("observations", "value"))

    def _rename_kv(self, names: dict[str, str]) -> None:
        """A KV type renamed (GigaKV, ManifoldKV once -- `requirements.LEGACY_KV`), read under
        its new name wherever it was stored under the old. By whole dtype name, so a module
        path or an environment variable that shares a prefix is left alone; idempotent."""
        for table, column in self.KV_NAMED:
            for old, new in names.items():
                self.db.execute(
                    f"UPDATE {table} SET {column} = replace({column}, ?, ?)"
                    f" WHERE {column} LIKE ?", (old, new, f"%{old}%"))

    def _has_meta(self) -> bool:
        return self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
        ).fetchone() is not None

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- configurations ---------------------------------------------------------

    @_locked
    def add(
        self,
        config: EngineConfig,
        *,
        origin: str = "authored",
        derived_by: str | None = None,
        derived_from: str | None = None,
        description: str | None = None,
    ) -> str:
        """Store a configuration and return its id. The name must be free."""
        ids.check_name(config.name)
        cid = ids.mint(ids.CONFIGURATION)
        now = _now()
        try:
            self.db.execute(
                "INSERT INTO configs (id, name, doc, origin, derived_by, derived_from,"
                " description, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (cid, config.name, json.dumps(config.to_doc()), origin, derived_by,
                 derived_from, description, now, now),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"a configuration named {config.name!r} already exists") from exc
        self.db.commit()
        return cid

    @_locked
    def get(self, ref: str) -> ConfigEntry | None:
        """Look up by id or by name. Ids win, so a name shaped like an id cannot shadow."""
        row = self.db.execute("SELECT * FROM configs WHERE id = ?", (ref,)).fetchone()
        if row is None:
            row = self.db.execute("SELECT * FROM configs WHERE name = ?", (ref,)).fetchone()
        return None if row is None else self._entry(row)

    @_locked
    def list(self) -> list[ConfigEntry]:
        rows = self.db.execute("SELECT * FROM configs ORDER BY name").fetchall()
        return [self._entry(r) for r in rows]

    @_locked
    def rename(self, ref: str, new_name: str) -> None:
        """The reason identity is not the name."""
        ids.check_name(new_name)
        entry = self._require(ref)
        try:
            self.db.execute("UPDATE configs SET name = ?, updated_at = ? WHERE id = ?",
                            (new_name, _now(), entry.id))
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"a configuration named {new_name!r} already exists") from exc
        self.db.commit()

    @_locked
    def describe(self, ref: str, description: str | None) -> None:
        entry = self._require(ref)
        self.db.execute("UPDATE configs SET description = ?, updated_at = ? WHERE id = ?",
                        (description, _now(), entry.id))
        self.db.commit()

    @_locked
    def update(self, ref: str, config: EngineConfig) -> None:
        """Replace the invocation. Runs already recorded stay attached, and stay true of
        what they measured -- which is why they carry their own fingerprint."""
        entry = self._require(ref)
        self.db.execute(
            "UPDATE configs SET doc = ?, name = ?, updated_at = ? WHERE id = ?",
            (json.dumps(config.to_doc()), config.name, _now(), entry.id),
        )
        self.db.commit()

    @_locked
    def delete(self, ref: str) -> None:
        entry = self._require(ref)
        users = [i.name for i in self.intents() if i.configuration_id == entry.id]
        if users:
            raise ValueError(f"{entry.name!r} is the configuration of intent(s) "
                             f"{', '.join(map(repr, users))}")
        self.db.execute("DELETE FROM configs WHERE id = ?", (entry.id,))
        self.db.commit()

    # -- runs -------------------------------------------------------------------

    @_locked
    def record_run(
        self,
        ref: str,
        *,
        outcome: str,
        facts: dict[str, str] | None = None,
        fingerprint: dict[str, str] | None = None,
        failure_kind: str | None = None,
        failure_summary: str | None = None,
        startup_seconds: float | None = None,
        compile_state: str | None = None,
        run_id: str | None = None,
        slot_id: str | None = None,
    ) -> str:
        """Record a start. `run_id` when the id was minted earlier -- an engine's id is
        its run's, and the engine exists before its start has an outcome."""
        entry = self._require(ref)
        rid = run_id or ids.mint(ids.RUN)
        self.db.execute(
            "INSERT INTO runs (id, config_id, started_at, outcome, failure_kind,"
            " failure_summary, startup_seconds, compile_state, became_ready, facts,"
            " fingerprint, slot_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (rid, entry.id, _now(), outcome, failure_kind, failure_summary,
             startup_seconds, compile_state, int(outcome == "ready"),
             json.dumps(facts or {}), json.dumps(fingerprint or {}), slot_id),
        )
        self.db.commit()
        return rid

    @_locked
    def close_run(
        self,
        run_id: str,
        *,
        outcome: str,
        failure_kind: str | None = None,
        failure_summary: str | None = None,
    ) -> None:
        """Revise a run's outcome once the engine is gone.

        A start that succeeded and an engine that then died are one run, not two: the
        alternative double-counts every start and makes "has this ever worked" wrong.
        """
        self.db.execute(
            "UPDATE runs SET outcome = ?, failure_kind = ?, failure_summary = ?"
            " WHERE id = ?", (outcome, failure_kind, failure_summary, run_id))
        self.db.commit()

    @_locked
    def runs(self, ref: str, limit: int = 50) -> list[RunRecord]:
        entry = self._require(ref)
        rows = self.db.execute(
            "SELECT * FROM runs WHERE config_id = ? ORDER BY started_at DESC, rowid DESC"
            " LIMIT ?", (entry.id, limit)).fetchall()
        return [self._run(r) for r in rows]

    # -- slots ------------------------------------------------------------------

    @_locked
    def add_slot(self, name: str, gpus: list[int], vram_gib: float,
                 description: str | None = None) -> str:
        ids.check_name(name)
        if not gpus or len(set(gpus)) != len(gpus) or any(g < 0 for g in gpus):
            raise ValueError("a slot names one or more distinct GPUs by index")
        if vram_gib <= 0:
            raise ValueError("a slot's VRAM budget must be positive")
        sid = ids.mint(ids.SLOT)
        now = _now()
        try:
            self.db.execute(
                "INSERT INTO slots VALUES (?,?,?,?,?,?)",
                (sid, name, description,
                 json.dumps({"gpus": list(gpus), "vram_gib": vram_gib}), now, now))
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"a slot named {name!r} already exists") from exc
        self.db.commit()
        return sid

    @_locked
    def slots(self) -> list[Slot]:
        return [self._slot(r) for r in
                self.db.execute("SELECT * FROM slots ORDER BY name").fetchall()]

    @_locked
    def get_slot(self, ref: str) -> Slot | None:
        row = self._by_id_or_name("slots", ref)
        return None if row is None else self._slot(row)

    @_locked
    def delete_slot(self, ref: str) -> None:
        """A slot, and what was fitted to it -- a fit for a slot that is gone can never be
        used again -- with the configurations those fits found, unless linked by hand."""
        slot = self.get_slot(ref)
        if slot is None:
            raise KeyError(f"no slot {ref!r}")
        self.db.execute("DELETE FROM slots WHERE id = ?", (slot.id,))
        self._drop_fits_where("slot_id = ?", (slot.id,))
        self.db.commit()

    def _drop_fits_where(self, where: str, args: tuple) -> int:
        found = [r["config_id"] for r in self.db.execute(
            f"SELECT config_id FROM fits WHERE {where} AND config_id IS NOT NULL", args)]
        gone = self.db.execute(f"DELETE FROM fits WHERE {where}", args).rowcount
        linked = {i.configuration_id for i in self.intents()}
        kept = {r["config_id"] for r in self.db.execute(
            "SELECT config_id FROM fits WHERE config_id IS NOT NULL")}
        for cid in found:
            if cid not in linked and cid not in kept:
                self.db.execute("DELETE FROM configs WHERE id = ?", (cid,))
        return gone

    @_locked
    def drop_fit(self, intent_id: str, slot_id: str) -> int:
        """One intent's fit of one slot, and what it kept, unless something else runs it."""
        n = self._drop_fits_where("intent_id = ? AND slot_id = ?", (intent_id, slot_id))
        self.db.commit()
        return n

    @_locked
    def drop_orphan_fits(self, whole_box: str) -> int:
        """Fits for slots that no longer exist -- left by a store from before slots took
        theirs with them. The whole box is not a stored slot, and is not an orphan."""
        n = self._drop_fits_where("slot_id != ? AND slot_id NOT IN (SELECT id FROM slots)",
                                  (whole_box,))
        self.db.commit()
        return n

    @_locked
    def add_share_slot(self, name: str, devices: list[str], share: float,
                       description: str | None = None, any_of: bool = False) -> str:
        """A slot as a share of some cards, named by UUID: resolved to today's indices and
        a budget when an engine is placed (`Manager.slots`) -- an engine across all of
        them, or with `any_of`, on any one."""
        ids.check_name(name)
        _check_share(devices, share)
        sid = ids.mint(ids.SLOT)
        now = _now()
        doc = {"devices": list(devices), "share": share, **({"any_of": True} if any_of else {})}
        try:
            self.db.execute("INSERT INTO slots VALUES (?,?,?,?,?,?)",
                            (sid, name, description, json.dumps(doc), now, now))
        except sqlite3.IntegrityError:
            raise ValueError(f"a slot named {name!r} already exists") from None
        self.db.commit()
        return sid

    @_locked
    def update_slot(self, ref: str, *, name: str | None = None,
                    devices: list[str] | None = None, share: float | None = None,
                    description: str | None = None, any_of: bool | None = None) -> None:
        """Rename a slot, describe it, or change what it is a share of -- which changes its
        budget, and so stales what was fitted to it."""
        row = self._by_id_or_name("slots", ref)
        if row is None:
            raise KeyError(f"no slot {ref!r}")
        doc = json.loads(row["doc"])
        if devices is not None or share is not None or any_of is not None:
            devices = list(devices if devices is not None else doc.get("devices") or [])
            share = share if share is not None else doc.get("share")
            any_of = any_of if any_of is not None else bool(doc.get("any_of"))
            if not devices or share is None:
                raise ValueError("a slot defined by index is changed by defining it anew, "
                                 "as a share of its cards")
            _check_share(devices, share)
            doc = {"devices": devices, "share": share, **({"any_of": True} if any_of else {})}
        if name is not None:
            ids.check_name(name)
        try:
            self.db.execute("UPDATE slots SET name = ?, description = ?, doc = ?, "
                            "updated_at = ? WHERE id = ?",
                            (name or row["name"],
                             description if description is not None else row["description"],
                             json.dumps(doc), _now(), row["id"]))
        except sqlite3.IntegrityError:
            raise ValueError(f"a slot named {name!r} already exists") from None
        self.db.commit()

    @staticmethod
    def _slot(row: sqlite3.Row) -> Slot:
        doc = json.loads(row["doc"])
        if "devices" in doc:
            return Slot(row["id"], row["name"], (), 0.0, row["description"],
                        tuple(doc["devices"]), float(doc["share"]),
                        any_of=bool(doc.get("any_of")))
        return Slot(row["id"], row["name"], tuple(doc["gpus"]), float(doc["vram_gib"]),
                    row["description"])

    # -- intents ------------------------------------------------------------------

    @_locked
    def add_intent(self, name: str, handle: str, configuration: str | None = None, *,
                   description: str | None = None,
                   idle_release_minutes: float | None = None,
                   model: str | None = None,
                   modes: list[tuple[str, str | None]] | None = None,
                   requirements: Requirements | None = None,
                   output: dict | None = None,
                   origin: str = "authored") -> str:
        """An intent needs a configuration linked by hand, requirements to be rendered
        from, or both -- the link then overriding the render."""
        ids.check_name(name)
        ids.check_handle(handle)
        if configuration is None and requirements is None:
            raise ValueError("an intent needs requirements to render from, or a "
                             "configuration to run, or both")
        config = self._require(configuration) if configuration is not None else None
        model_id, links = self._modes(model, modes or [])
        if requirements is not None:
            requirements = check_requirements(requirements, self, model_id)
        output = check_output(output)
        iid = ids.mint(ids.INTENT)
        now = _now()
        self._claim_handle(handle)
        try:
            self.db.execute(
                "INSERT INTO intents VALUES (?,?,?,?,?,?,?,?,?)",
                (iid, name, handle, ids.handle_key(handle), description,
                 json.dumps({"configuration": config.id if config else None,
                             "idle_release_minutes": idle_release_minutes,
                             "model": model_id,
                             "modes": [{"mode": m.mode_id, "as": m.as_} for m in links],
                             "requirements": (requirements.to_doc()
                                              if requirements else None),
                             "output": output}),
                 origin, now, now))
        except sqlite3.IntegrityError as exc:
            self.db.rollback()
            raise ValueError(self._clash(name, handle)) from exc
        self.db.commit()
        return iid

    @_locked
    def intents(self) -> list[Intent]:
        return [self._intent(r) for r in
                self.db.execute("SELECT * FROM intents ORDER BY name").fetchall()]

    @_locked
    def get_intent(self, ref: str) -> Intent | None:
        row = self._by_id_or_name("intents", ref)
        return None if row is None else self._intent(row)

    @_locked
    def update_intent(self, ref: str, *, name: str | None = None,
                      description: str | None = None, configuration: str | None = None,
                      idle_release_minutes: float | None = None,
                      clear_idle_release: bool = False,
                      model: str | None = None,
                      modes: list[tuple[str, str | None]] | None = None,
                      requirements: Requirements | None = None,
                      clear_requirements: bool = False,
                      clear_configuration: bool = False,
                      output: dict | None = None,
                      clear_output: bool = False) -> None:
        """Everything but the handle, which changes only through `change_handle`. Modes,
        when given, replace the intent's; a new base model needs its modes to match.
        Requirements, when given, replace the intent's."""
        intent = self._require_intent(ref)
        doc = {"configuration": intent.configuration_id,
               "idle_release_minutes": intent.idle_release_minutes,
               "model": intent.model_id,
               "modes": [{"mode": m.mode_id, "as": m.as_} for m in intent.modes],
               "requirements": (intent.requirements.to_doc()
                                if intent.requirements else None),
               "output": intent.output}
        if clear_configuration:
            doc["configuration"] = None
        if clear_requirements:
            doc["requirements"] = None
        if model is not None or modes is not None:
            keep = [(m.mode_id, m.as_) for m in intent.modes] if modes is None else modes
            model_id, links = self._modes(model or intent.model_id, keep)
            doc["model"] = model_id
            doc["modes"] = [{"mode": m.mode_id, "as": m.as_} for m in links]
        if configuration is not None:
            doc["configuration"] = self._require(configuration).id
        if requirements is not None:
            doc["requirements"] = check_requirements(requirements, self,
                                                     doc["model"]).to_doc()
        elif doc["requirements"] is not None and doc["model"] != intent.model_id:
            # A new base model: its quants are not the old one's.
            check_requirements(Requirements.from_doc(doc["requirements"]), self,
                               doc["model"])
        if doc["configuration"] is None and doc["requirements"] is None:
            raise ValueError("an intent needs requirements to render from, or a "
                             "configuration to run, or both")
        if idle_release_minutes is not None or clear_idle_release:
            doc["idle_release_minutes"] = idle_release_minutes
        if output is not None or clear_output:
            doc["output"] = check_output(output)
        if name is not None:
            ids.check_name(name)
        try:
            self.db.execute(
                "UPDATE intents SET name = ?, description = ?, doc = ?, updated_at = ?"
                " WHERE id = ?",
                (name if name is not None else intent.name,
                 description if description is not None else intent.description,
                 json.dumps(doc), _now(), intent.id))
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"an intent named {name!r} already exists") from exc
        self.db.commit()

    @_locked
    def change_handle(self, ref: str, handle: str, *, keep_old: str = "retired") -> None:
        """Give an intent a new handle. The old one is `retired` -- refused, with a message
        naming its replacement -- unless kept as an `alias` that still resolves
        (`docs/design/identity.md`, "Client handles are the contract")."""
        if keep_old not in ("retired", "alias"):
            raise ValueError("the old handle is kept as 'retired' or 'alias'")
        ids.check_handle(handle)
        intent = self._require_intent(ref)
        if handle == intent.handle:
            return
        self._claim_handle(handle, for_intent=intent.id)
        try:
            self.db.execute(
                "UPDATE intents SET handle = ?, handle_key = ?, updated_at = ? WHERE id = ?",
                (handle, ids.handle_key(handle), _now(), intent.id))
        except sqlite3.IntegrityError as exc:
            self.db.rollback()
            raise ValueError(f"the handle {handle!r} is taken") from exc
        if ids.handle_key(handle) != ids.handle_key(intent.handle):
            self.db.execute(
                "INSERT OR REPLACE INTO former_handles VALUES (?,?,?,?,?)",
                (ids.handle_key(intent.handle), intent.handle, intent.id, keep_old, _now()))
        self.db.commit()

    @_locked
    def former_handles(self, ref: str) -> list[tuple[str, str]]:
        intent = self._require_intent(ref)
        return [(r["handle"], r["kind"]) for r in self.db.execute(
            "SELECT * FROM former_handles WHERE intent_id = ? ORDER BY replaced_at",
            (intent.id,)).fetchall()]

    @_locked
    def forget_handle(self, handle: str) -> None:
        """Drop a retired handle or an alias, so it neither resolves nor names a
        replacement."""
        self.db.execute("DELETE FROM former_handles WHERE handle_key = ?",
                        (ids.handle_key(handle),))
        self.db.commit()

    @_locked
    def resolve(self, model: str) -> Resolved | None:
        """What a client's model names: `handle` or `handle:mode`. Handles only -- never
        an id, never a name -- and a mode only one the intent exposes."""
        handle, colon, part = model.partition(":")
        found = self._resolve_handle(handle)
        if found is None or not colon:
            return found
        link = found.intent.mode(part)
        return None if link is None else Resolved(found.intent, found.via, link)

    def _resolve_handle(self, handle: str) -> Resolved | None:
        row = self.db.execute("SELECT * FROM intents WHERE handle = ?", (handle,)).fetchone()
        if row is not None:
            return Resolved(self._intent(row), "handle")
        former = self.db.execute("SELECT * FROM former_handles WHERE handle = ?",
                                 (handle,)).fetchone()
        if former is not None:
            intent = self.get_intent(former["intent_id"])
            if intent is not None:
                return Resolved(intent, "alias" if former["kind"] == "alias" else "retired")
        return None

    def _modes(self, model: str | None,
               modes: list[tuple[str, str | None]]) -> tuple[str | None, list[ModeLink]]:
        """Resolve a base model and the modes to expose from it, by id or by name."""
        if model is None:
            if modes:
                raise ValueError("modes belong to a base model; name one")
            return None, []
        base = self.get_entry(model) or self.find_entry("model", model)
        if base is None or base.kind != "model":
            raise KeyError(f"no base model {model!r} in the catalogue")
        links: list[ModeLink] = []
        for ref, as_ in modes:
            mode = self.get_entry(ref) or self.find_entry("mode", ref, base.id)
            if mode is None or mode.kind != "mode" or mode.parent != base.id:
                raise KeyError(f"{base.name} has no mode {ref!r}")
            part = as_ or mode.name
            if not ids.HANDLE.fullmatch(part):
                raise ValueError(f"{part!r} cannot follow a colon in a model name: letters, "
                                 f"digits, '.', '_' and '-', at most 64")
            if any(l.as_ == part for l in links):
                raise ValueError(f"two modes would both be {part!r}")
            links.append(ModeLink(mode.id, part))
        return base.id, links

    @_locked
    def delete_intent(self, ref: str) -> None:
        """An intent, its fits, and the configurations they found -- which were its own --
        unless another intent was linked to one by hand. And the configuration it was
        linked to by hand, unless another intent or a fit runs it: pasted for it on the
        Models page, nothing else showed or ran it after (a "test" one, found still naming
        its revision on the Storage page, 2026-12-11)."""
        intent = self._require_intent(ref)
        found = [r["config_id"] for r in self.db.execute(
            "SELECT config_id FROM fits WHERE intent_id = ? AND config_id IS NOT NULL",
            (intent.id,)).fetchall()]
        own = intent.configuration_id
        self.db.execute("DELETE FROM intents WHERE id = ?", (intent.id,))
        linked = {i.configuration_id for i in self.intents()}
        fitted = {r["config_id"] for r in self.db.execute(
            "SELECT config_id FROM fits WHERE intent_id != ? AND config_id IS NOT NULL",
            (intent.id,)).fetchall()}
        for cid in found + ([own] if own and own not in found and own not in fitted else []):
            if cid not in linked:
                self.db.execute("DELETE FROM configs WHERE id = ?", (cid,))
        if self.settings()["default_intent"] == intent.id:
            self.db.execute("DELETE FROM settings WHERE key = 'default_intent'")
        # Keys that could use it can no longer -- and one that could use nothing else now
        # uses nothing, rather than everything.
        for row in self.db.execute("SELECT id, models FROM api_keys "
                                   "WHERE models IS NOT NULL").fetchall():
            models = json.loads(row["models"])
            if intent.id in models:
                self.db.execute("UPDATE api_keys SET models = ? WHERE id = ?",
                                (json.dumps([m for m in models if m != intent.id]), row["id"]))
        self.db.commit()

    def _claim_handle(self, handle: str, for_intent: str | None = None) -> None:
        """A handle is free if no intent has it now. A former handle -- retired or an
        alias -- can be reused, and reuse removes it from where it was."""
        key = ids.handle_key(handle)
        current = self.db.execute("SELECT id, handle FROM intents WHERE handle_key = ?",
                                  (key,)).fetchone()
        if current is not None and current["id"] != for_intent:
            raise ValueError(f"the handle {handle!r} is taken"
                             + (f" (as {current['handle']!r}, which differs only in case)"
                                if current["handle"] != handle else ""))
        self.db.execute("DELETE FROM former_handles WHERE handle_key = ?", (key,))

    def _clash(self, name: str, handle: str) -> str:
        if self.db.execute("SELECT 1 FROM intents WHERE name = ?", (name,)).fetchone():
            return f"an intent named {name!r} already exists"
        return f"the handle {handle!r} is taken"

    def _require_intent(self, ref: str) -> Intent:
        intent = self.get_intent(ref)
        if intent is None:
            raise KeyError(f"no intent {ref!r}")
        return intent

    @staticmethod
    def _intent(row: sqlite3.Row) -> Intent:
        doc = json.loads(row["doc"])
        return Intent(row["id"], row["name"], row["handle"], doc.get("configuration"),
                      row["description"], doc.get("idle_release_minutes"), row["origin"],
                      doc.get("model"),
                      tuple(ModeLink(m["mode"], m["as"]) for m in doc.get("modes", [])),
                      Requirements.from_doc(doc["requirements"])
                      if doc.get("requirements") else None,
                      doc.get("output"))

    # -- catalogue -----------------------------------------------------------------

    @_locked
    def upsert_shipped(self, kind: str, parent: str, name: str, doc: dict,
                       description: str | None = None,
                       renamed_from: list[str] | tuple[str, ...] = ()) -> str:
        """Load one shipped entry, keeping its id across reloads.

        Matched by natural key -- this name, or any it had before (`renamed_from`) -- so a
        rename moves the row instead of withdrawing one entry and adding another, and every
        reference held to it stays good. Shipped rows are replaced wholesale: nothing a
        user did lives in one, so a reload is never a merge.
        """
        row = None
        for candidate in (name, *renamed_from):
            row = self.db.execute(
                "SELECT * FROM catalogue WHERE kind = ? AND parent = ? AND name = ?"
                " AND origin = 'shipped'", (kind, parent, candidate)).fetchone()
            if row is not None:
                break
        now = _now()
        if row is None:
            eid = ids.mint(ids.CATALOGUE)
            self.db.execute("INSERT INTO catalogue VALUES (?,?,?,?,?,?,?,0,?,?)",
                            (eid, kind, parent, name, description, json.dumps(doc),
                             "shipped", now, now))
        else:
            eid = row["id"]
            self.db.execute(
                "UPDATE catalogue SET name = ?, description = ?, doc = ?, withdrawn = 0,"
                " updated_at = ? WHERE id = ?",
                (name, description, json.dumps(doc), now, eid))
        return eid

    @_locked
    def withdraw_shipped(self, keep: set[str]) -> list[str]:
        """Withdraw every shipped entry not in `keep`: gone from the shipped file, so it
        cannot be newly chosen, while anything already pointing at it keeps working."""
        gone = [r["id"] for r in self.db.execute(
            "SELECT id FROM catalogue WHERE origin = 'shipped' AND withdrawn = 0")
            if r["id"] not in keep]
        self.db.executemany("UPDATE catalogue SET withdrawn = 1 WHERE id = ?",
                            [(i,) for i in gone])
        return gone

    @_locked
    def hub_mode(self, parent: str, repo: str) -> CatalogueEntry | None:
        """The mode made when a base model's LoRA from `repo` was chosen from the hub index,
        if one has been (`hub_index.py`)."""
        row = self.db.execute(
            "SELECT m.* FROM catalogue m JOIN catalogue l ON json_extract(m.doc, '$.lora') = l.id"
            " WHERE m.kind = 'mode' AND m.origin = 'hub' AND m.parent = ?"
            " AND json_extract(l.doc, '$.repo') = ?", (parent, repo)).fetchone()
        return None if row is None else self._entry_of(row)

    @_locked
    def add_hub(self, parent: str, name: str, lora: dict, template: dict | None,
                description: str | None = None) -> str:
        """A LoRA chosen from the hub index, made into catalogue entries: the LoRA, its
        template if one is given, and the mode binding them -- all under `name`, and only
        the mode offered. Kept whatever the index later says; returns the mode's id."""
        now = _now()
        rows, mode = [], {}
        for kind, doc in (("lora", lora), ("chat_template", template)):
            if doc is None:
                continue
            eid = ids.mint(ids.CATALOGUE)
            rows.append((eid, kind, parent, name, None, json.dumps(doc), "hub", now, now))
            mode[kind] = eid
        if template is not None:
            mode["template_opt_in"] = True
        mode_id = ids.mint(ids.CATALOGUE)
        rows.append((mode_id, "mode", parent, name, description, json.dumps(mode), "hub", now,
                     now))
        try:
            self.db.executemany("INSERT INTO catalogue VALUES (?,?,?,?,?,?,?,0,?,?)", rows)
        except sqlite3.IntegrityError as exc:
            self.db.rollback()
            raise ValueError(f"{name!r} is taken in this model's catalogue") from exc
        self.db.commit()
        return mode_id

    @_locked
    def set_hub_template(self, mode_id: str, template: dict | None) -> None:
        """Bind a hub mode's adapter's own template to it -- `template`, the entry it is
        made from -- or, with None, let it go. Its entry is kept when let go, under the
        mode's name, so binding it again finds it."""
        mode = self.get_entry(mode_id)
        if mode is None or mode.kind != "mode" or mode.origin != "hub":
            raise ValueError(f"{mode_id!r} is not a mode made from the hub index")
        doc = {k: v for k, v in mode.doc.items() if k not in ("chat_template", "template_opt_in")}
        now = _now()
        if template is not None:
            found = self.find_entry("chat_template", mode.name, mode.parent)
            if found is not None and found.origin != "hub":
                raise ValueError(f"{mode.name!r} is taken by another template in this "
                                 f"model's catalogue")
            if found is None:
                eid = ids.mint(ids.CATALOGUE)
                self.db.execute("INSERT INTO catalogue VALUES (?,?,?,?,?,?,?,0,?,?)",
                                (eid, "chat_template", mode.parent, mode.name, None,
                                 json.dumps(template), "hub", now, now))
            else:
                eid = found.id
                if found.doc != template:
                    self.db.execute("UPDATE catalogue SET doc = ?, updated_at = ? WHERE id = ?",
                                    (json.dumps(template), now, eid))
                    # Another template than the one pinned: read and pinned afresh.
                    self.db.execute("DELETE FROM template_pins WHERE entry_id = ?", (eid,))
            doc.update(chat_template=eid, template_opt_in=True)
        self.db.execute("UPDATE catalogue SET doc = ?, updated_at = ? WHERE id = ?",
                        (json.dumps(doc), now, mode_id))
        self.db.commit()

    def commit(self) -> None:
        with self._lock:
            self.db.commit()

    @_locked
    def catalogue(self, kind: str | None = None, parent: str | None = None,
                  withdrawn: bool = False) -> list[CatalogueEntry]:
        sql, args = "SELECT * FROM catalogue WHERE 1=1", []
        if kind is not None:
            sql += " AND kind = ?"
            args.append(kind)
        if parent is not None:
            sql += " AND parent = ?"
            args.append(parent)
        if not withdrawn:
            sql += " AND withdrawn = 0"
        return [self._entry_of(r) for r in
                self.db.execute(sql + " ORDER BY kind, name", args).fetchall()]

    @_locked
    def get_entry(self, ref: str) -> CatalogueEntry | None:
        row = self.db.execute("SELECT * FROM catalogue WHERE id = ?", (ref,)).fetchone()
        return None if row is None else self._entry_of(row)

    @_locked
    def find_entry(self, kind: str, name: str, parent: str = "") -> CatalogueEntry | None:
        """By name, for people: a base model by its repository id, anything else by its
        name within its base model."""
        row = self.db.execute(
            "SELECT * FROM catalogue WHERE kind = ? AND parent = ? AND name = ?"
            " ORDER BY withdrawn", (kind, parent, name)).fetchone()
        return None if row is None else self._entry_of(row)

    @staticmethod
    def _entry_of(row: sqlite3.Row) -> CatalogueEntry:
        return CatalogueEntry(row["id"], row["kind"], row["parent"], row["name"],
                              row["description"], json.loads(row["doc"]), row["origin"],
                              bool(row["withdrawn"]))

    @_locked
    def pin_template(self, entry_id: str, text: str, revision: str | None,
                     path: str | None) -> None:
        self.db.execute("INSERT OR REPLACE INTO template_pins VALUES (?,?,?,?,?)",
                        (entry_id, revision, path,
                         hashlib.sha256(text.encode()).hexdigest(), _now()))
        self.db.commit()

    @_locked
    def template_pin(self, entry_id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM template_pins WHERE entry_id = ?",
                              (entry_id,)).fetchone()
        return None if row is None else dict(row)

    @_locked
    def unpin_template(self, entry_id: str) -> None:
        """Let the next engine that needs this template read it at the repo's current
        revision, and pin that."""
        self.db.execute("DELETE FROM template_pins WHERE entry_id = ?", (entry_id,))
        self.db.commit()

    @_locked
    def ref_pin(self, repo: str, ref: str) -> str | None:
        """The commit `repo`'s branch `ref` is held to, if it has been pinned."""
        row = self.db.execute("SELECT commit_id FROM ref_pins WHERE repo = ? AND ref = ?",
                              (repo, ref)).fetchone()
        return None if row is None else row["commit_id"]

    @_locked
    def pin_ref(self, repo: str, ref: str, commit: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO ref_pins VALUES (?,?,?,?)",
                        (repo, ref, commit, _now()))
        self.db.commit()

    @_locked
    def ref_pins(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM ref_pins ORDER BY repo, ref")]

    @_locked
    def set_hub_revision(self, entry_id: str, commit: str) -> None:
        """Move a LoRA made from the hub index to another commit of its repo: an update
        approved. Only such an entry: a shipped one's revision is the catalogue's."""
        entry = self.get_entry(entry_id)
        if entry is None or entry.origin != "hub":
            raise ValueError(f"{entry_id!r} is not an entry made from the hub index")
        self.db.execute("UPDATE catalogue SET doc = ?, updated_at = ? WHERE id = ?",
                        (json.dumps({**entry.doc, "revision": commit}), _now(), entry_id))
        self.db.commit()

    @_locked
    def model_facts(self, repo: str, revision: str) -> dict | None:
        row = self.db.execute("SELECT * FROM model_facts WHERE repo = ? AND revision = ?",
                              (repo, revision)).fetchone()
        return None if row is None else {"facts": json.loads(row["facts"]),
                                         "plugin": row["plugin"],
                                         "computed_at": row["computed_at"]}

    @_locked
    def put_model_facts(self, repo: str, revision: str, facts: dict,
                        plugin: str | None) -> None:
        self.db.execute("INSERT OR REPLACE INTO model_facts VALUES (?,?,?,?,?)",
                        (repo, revision, plugin, json.dumps(facts), _now()))
        self.db.commit()

    @_locked
    def effort_probe(self, key: str) -> dict | None:
        row = self.db.execute("SELECT result FROM effort_probes WHERE key = ?",
                              (key,)).fetchone()
        return None if row is None else json.loads(row["result"])

    @_locked
    def put_effort_probe(self, key: str, result: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO effort_probes VALUES (?,?,?)",
                        (key, json.dumps(result), _now()))
        self.db.commit()

    # -- fits ----------------------------------------------------------------------

    @_locked
    def mark_fit(self, intent_id: str, slot_id: str, **marks) -> None:
        """Add to what a fit records, keeping when it was fitted."""
        row = self.db.execute("SELECT doc FROM fits WHERE intent_id = ? AND slot_id = ?",
                              (intent_id, slot_id)).fetchone()
        if row is None:
            return
        doc = {**json.loads(row["doc"]), **marks}
        self.db.execute("UPDATE fits SET doc = ? WHERE intent_id = ? AND slot_id = ?",
                        (json.dumps(doc), intent_id, slot_id))
        self.db.commit()

    @_locked
    def put_fit(self, intent_id: str, slot_id: str, config_id: str | None, tier: int,
                doc: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO fits VALUES (?,?,?,?,?,?)",
                        (intent_id, slot_id, config_id, tier, json.dumps(doc), _now()))
        self.db.commit()

    @_locked
    def fits(self, intent_id: str | None = None) -> list[Fit]:
        rows = self.db.execute(
            "SELECT * FROM fits" + (" WHERE intent_id = ?" if intent_id else "")
            + " ORDER BY intent_id, slot_id", (intent_id,) if intent_id else ()).fetchall()
        return [Fit(r["intent_id"], r["slot_id"], r["config_id"], r["tier"],
                    json.loads(r["doc"]), r["fitted_at"]) for r in rows]

    def get_fit(self, intent_id: str, slot_id: str) -> Fit | None:
        return next((f for f in self.fits(intent_id) if f.slot_id == slot_id), None)

    @_locked
    def unfitted_trials(self) -> list[str]:
        """Configurations a fit started and never kept -- left by a manager that stopped
        mid-fit. Nothing refers to them: not a fit, not an intent."""
        rows = self.db.execute(
            "SELECT id FROM configs WHERE derived_by = 'fit' AND id NOT IN"
            " (SELECT config_id FROM fits WHERE config_id IS NOT NULL)").fetchall()
        used = {i.configuration_id for i in self.intents()}
        return [r["id"] for r in rows if r["id"] not in used]

    # -- observations --------------------------------------------------------------

    @_locked
    def unobserve(self, key: str) -> None:
        self.db.execute("DELETE FROM observations WHERE key = ?", (key,))
        self.db.commit()

    @_locked
    def observe(self, key: str, value: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO observations VALUES (?, ?, ?)",
                        (key, json.dumps(value), _now()))
        self.db.commit()

    # -- devices ----------------------------------------------------------------------

    @_locked
    def saw_device(self, uuid: str, name: str, total_gib: float, index: int) -> None:
        """A device detected now: what it is and where, keeping what the person set."""
        row = self.db.execute("SELECT doc FROM devices WHERE uuid = ?", (uuid,)).fetchone()
        doc = json.loads(row["doc"]) if row else {}
        doc.update(name=name, total_gib=total_gib, index=index)
        self.db.execute("INSERT OR REPLACE INTO devices VALUES (?, ?, ?)",
                        (uuid, json.dumps(doc), _now()))
        self.db.commit()

    @_locked
    def devices(self) -> dict[str, dict]:
        """Every device ever seen, by UUID -- present or not."""
        return {r["uuid"]: {**json.loads(r["doc"]), "seen_at": r["updated_at"]}
                for r in self.db.execute("SELECT * FROM devices ORDER BY uuid").fetchall()}

    @_locked
    def set_capacity(self, uuid: str, gib: float | None, assumed: dict | None = None) -> None:
        """How much of a device is the appliance's to share out; None for all of it. With
        `assumed`, what a default was worked out from, until a person sets one."""
        row = self.db.execute("SELECT doc FROM devices WHERE uuid = ?", (uuid,)).fetchone()
        if row is None:
            raise KeyError(f"no device {uuid!r}")
        doc = json.loads(row["doc"])
        if gib is not None and not 0 < gib <= doc.get("total_gib", gib):
            raise ValueError(f"a device's space is above 0 and at most its "
                             f"{doc.get('total_gib')} GiB")
        doc["capacity_gib"] = gib
        if assumed is None:
            doc.pop("capacity_assumed", None)
        else:
            doc["capacity_assumed"] = assumed
        self.db.execute("UPDATE devices SET doc = ?, updated_at = ? WHERE uuid = ?",
                        (json.dumps(doc), _now(), uuid))
        self.db.commit()

    @_locked
    def observations(self) -> dict[str, dict]:
        return {r["key"]: {**json.loads(r["value"]), "observed_at": r["observed_at"]}
                for r in self.db.execute("SELECT * FROM observations").fetchall()}

    @_locked
    def observation(self, key: str) -> dict | None:
        row = self.db.execute("SELECT * FROM observations WHERE key = ?", (key,)).fetchone()
        return None if row is None else {**json.loads(row["value"]),
                                         "observed_at": row["observed_at"]}

    # -- settings ------------------------------------------------------------------

    @_locked
    def secret(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM secrets WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    @_locked
    def set_secret(self, key: str, value: str | None) -> None:
        if value is None:
            self.db.execute("DELETE FROM secrets WHERE key = ?", (key,))
        else:
            self.db.execute("INSERT OR REPLACE INTO secrets VALUES (?, ?, ?)",
                            (key, value, _now()))
        self.db.commit()

    def settings(self) -> dict[str, object]:
        out = dict(SETTINGS_DEFAULTS)
        for row in self.db.execute("SELECT * FROM settings").fetchall():
            out[row["key"]] = json.loads(row["value"])
        return out

    @_locked
    def set_setting(self, key: str, value: object) -> None:
        if key not in SETTINGS_DEFAULTS:
            raise KeyError(f"no setting {key!r}; there are {', '.join(SETTINGS_DEFAULTS)}")
        if key == "models_owned_by" and (not isinstance(value, str) or not value.strip()):
            raise ValueError("models_owned_by is a name, such as untwisted, vllm or lmstudio")
        if key == "placement" and value not in ("best", "smallest"):
            raise ValueError("placement is 'best' or 'smallest'")
        if key in ("output_share", "output_cap"):
            check_output({key.removeprefix("output_"): value})
        if type(value) is not type(SETTINGS_DEFAULTS[key]) and not (
                isinstance(SETTINGS_DEFAULTS[key], float) and isinstance(value, int)
                and not isinstance(value, bool)):
            raise ValueError(f"{key} takes a {type(SETTINGS_DEFAULTS[key]).__name__}")
        self.db.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)",
                        (key, json.dumps(value)))
        self.db.commit()

    # -- accounts, logins and keys (auth.py) ------------------------------------------

    @_locked
    def add_user(self, name: str, password: str) -> str:
        from vllm_untwisted import auth
        ids.check_name(name)
        uid = ids.mint(ids.USER)
        try:
            self.db.execute("INSERT INTO users VALUES (?,?,?,?,NULL)",
                            (uid, name.strip(), auth.hash_password(password), _now()))
        except sqlite3.IntegrityError:
            raise ValueError(f"an account named {name!r} already exists") from None
        self.db.commit()
        return uid

    @_locked
    def users(self) -> list[User]:
        return [self._user(r) for r in self.db.execute("SELECT * FROM users ORDER BY name")]

    @_locked
    def get_user(self, ref: str) -> User | None:
        row = self.db.execute("SELECT * FROM users WHERE id = ? OR name = ?",
                              (ref, ref)).fetchone()
        return None if row is None else self._user(row)

    @_locked
    def set_password(self, ref: str, password: str) -> None:
        """A new password, and every login and personal key of the old one ended: whoever
        held them may be why it changed."""
        from vllm_untwisted import auth
        user = self.get_user(ref)
        if user is None:
            raise KeyError(f"no account {ref!r}")
        self.db.execute("UPDATE users SET password = ? WHERE id = ?",
                        (auth.hash_password(password), user.id))
        self.db.execute("DELETE FROM sessions WHERE user_id = ?", (user.id,))
        self.db.commit()

    @_locked
    def delete_user(self, ref: str) -> None:
        user = self.get_user(ref)
        if user is None:
            raise KeyError(f"no account {ref!r}")
        for table in ("sessions", "api_keys"):
            self.db.execute(f"DELETE FROM {table} WHERE user_id = ?", (user.id,))
        self.db.execute("DELETE FROM users WHERE id = ?", (user.id,))
        self.db.commit()

    @_locked
    def check_login(self, name: str, password: str) -> User | None:
        """The account, if the password is its own. As slow to refuse an unknown name as a
        wrong password, so a name cannot be found out by timing."""
        from vllm_untwisted import auth
        row = self.db.execute("SELECT * FROM users WHERE name = ?", (name.strip(),)).fetchone()
        ok = auth.check_password(password, row["password"] if row else auth.decoy())
        if row is None or not ok:
            return None
        self.db.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (_now(), row["id"]))
        self.db.commit()
        return self._user(row)

    @_locked
    def open_session(self, user_id: str) -> str:
        """A login: the token for its cookie, which is not kept."""
        from vllm_untwisted import auth
        secret = auth.token()
        now = _now()
        self.db.execute("INSERT INTO sessions VALUES (?,?,?,?)",
                        (auth.digest(secret), user_id, now, now))
        self.db.commit()
        return secret

    @_locked
    def session_user(self, secret: str) -> User | None:
        """Whose login this is, if it is one and has been used within `SESSION_DAYS` --
        and it is used now, which keeps it."""
        from vllm_untwisted import auth
        digest = auth.digest(secret)
        row = self.db.execute("SELECT * FROM sessions WHERE digest = ?", (digest,)).fetchone()
        if row is None:
            return None
        seen = datetime.fromisoformat(row["seen_at"])
        now = datetime.now(UTC)
        if (now - seen).total_seconds() > SESSION_DAYS * 86400:
            self.db.execute("DELETE FROM sessions WHERE digest = ?", (digest,))
            self.db.commit()
            return None
        if (now - seen).total_seconds() > KEY_USE_EVERY_S:
            self.db.execute("UPDATE sessions SET seen_at = ? WHERE digest = ?", (_now(), digest))
            self.db.commit()
        user = self.db.execute("SELECT * FROM users WHERE id = ?", (row["user_id"],)).fetchone()
        return None if user is None else self._user(user)

    @_locked
    def close_session(self, secret: str) -> None:
        from vllm_untwisted import auth
        self.db.execute("DELETE FROM sessions WHERE digest = ?", (auth.digest(secret),))
        self.db.commit()

    @_locked
    def add_key(self, name: str, scope: str = "serve", *, user_id: str | None = None,
                models: list[str] | None = None,
                extras: list[str] | tuple[str, ...] = ()) -> tuple[ApiKey, str]:
        """A key, and the key itself -- shown this once."""
        from vllm_untwisted import auth
        ids.check_name(name)
        self._check_key(scope, user_id, models, extras)
        secret = auth.new_key()
        kid = ids.mint(ids.KEY)
        self.db.execute("INSERT INTO api_keys VALUES (?,?,?,?,?,?,1,?,?,?,NULL)",
                        (kid, name.strip(), auth.shown(secret), auth.digest(secret), scope,
                         user_id, None if models is None else json.dumps(list(models)),
                         json.dumps(list(extras)), _now()))
        self.db.commit()
        return self.get_key(kid), secret

    def _check_key(self, scope, user_id, models, extras) -> None:
        if scope not in ("serve", "manage"):
            raise ValueError("a key is for serving (the router) or managing (the API)")
        if scope == "manage" and (user_id is None or models is not None or extras):
            raise ValueError("a managing key acts for an account, on everything it may")
        unknown = [x for x in extras if x not in KEY_EXTRAS]
        if unknown:
            raise ValueError(f"no extra {unknown[0]!r}; there are {', '.join(KEY_EXTRAS)}")
        for ref in models or ():
            if self.db.execute("SELECT 1 FROM intents WHERE id = ?", (ref,)).fetchone() is None:
                raise ValueError(f"no intent {ref!r}")

    @_locked
    def keys(self, scope: str | None = None, user_id: str | None = None) -> list[ApiKey]:
        rows = self.db.execute("SELECT * FROM api_keys ORDER BY created_at").fetchall()
        return [k for k in map(self._key, rows)
                if (scope is None or k.scope == scope)
                and (user_id is None or k.user_id == user_id)]

    @_locked
    def get_key(self, kid: str) -> ApiKey | None:
        row = self.db.execute("SELECT * FROM api_keys WHERE id = ?", (kid,)).fetchone()
        return None if row is None else self._key(row)

    @_locked
    def update_key(self, kid: str, *, name: str | None = None, enabled: bool | None = None,
                   models: list[str] | None = None, clear_models: bool = False,
                   extras: list[str] | None = None) -> ApiKey:
        key = self.get_key(kid)
        if key is None:
            raise KeyError(f"no key {kid!r}")
        if name is not None:
            ids.check_name(name)
        new_models = None if clear_models else (models if models is not None else key.models)
        new_extras = extras if extras is not None else key.extras
        self._check_key(key.scope, key.user_id, None if new_models is None else list(new_models),
                        list(new_extras))
        self.db.execute(
            "UPDATE api_keys SET name = ?, enabled = ?, models = ?, extras = ? WHERE id = ?",
            ((name or key.name).strip(), int(key.enabled if enabled is None else enabled),
             None if new_models is None else json.dumps(list(new_models)),
             json.dumps(list(new_extras)), kid))
        self.db.commit()
        return self.get_key(kid)

    @_locked
    def reset_key(self, kid: str) -> tuple[ApiKey, str]:
        """The same key -- its name, what it may use -- under a new secret; the old one
        stops working now."""
        from vllm_untwisted import auth
        if self.get_key(kid) is None:
            raise KeyError(f"no key {kid!r}")
        secret = auth.new_key()
        self.db.execute("UPDATE api_keys SET shown = ?, digest = ?, last_used_at = NULL "
                        "WHERE id = ?", (auth.shown(secret), auth.digest(secret), kid))
        self.db.commit()
        return self.get_key(kid), secret

    @_locked
    def delete_key(self, kid: str) -> None:
        if self.db.execute("DELETE FROM api_keys WHERE id = ?", (kid,)).rowcount == 0:
            raise KeyError(f"no key {kid!r}")
        self.db.commit()

    @_locked
    def key_for(self, secret: str, scope: str) -> ApiKey | None:
        """The enabled key of this scope this is, if any -- and it is used now."""
        from vllm_untwisted import auth
        row = self.db.execute("SELECT * FROM api_keys WHERE digest = ? AND scope = ?",
                              (auth.digest(secret), scope)).fetchone()
        if row is None or not row["enabled"]:
            return None
        last = row["last_used_at"]
        if last is None or (datetime.now(UTC)
                            - datetime.fromisoformat(last)).total_seconds() > KEY_USE_EVERY_S:
            self.db.execute("UPDATE api_keys SET last_used_at = ? WHERE id = ?",
                            (_now(), row["id"]))
            self.db.commit()
        return self._key(row)

    @staticmethod
    def _user(row: sqlite3.Row) -> User:
        return User(row["id"], row["name"], row["created_at"], row["last_login_at"])

    @staticmethod
    def _key(row: sqlite3.Row) -> ApiKey:
        return ApiKey(row["id"], row["name"], row["shown"], row["scope"], row["user_id"],
                      bool(row["enabled"]),
                      None if row["models"] is None else tuple(json.loads(row["models"])),
                      tuple(json.loads(row["extras"])), row["created_at"], row["last_used_at"])

    # -- engine sessions ----------------------------------------------------------

    @_locked
    def record_session(self, rec: Recorded) -> None:
        self.db.execute("INSERT OR IGNORE INTO engine_sessions VALUES (?,?,?,?)",
                        (rec.sid, rec.leader_start, rec.boot, _now()))
        self.db.commit()

    @_locked
    def forget_session(self, rec: Recorded) -> None:
        self.db.execute("DELETE FROM engine_sessions WHERE sid = ? AND leader_start = ?"
                        " AND boot = ?", (rec.sid, rec.leader_start, rec.boot))
        self.db.commit()

    @_locked
    def sessions(self) -> list[Recorded]:
        return [Recorded(r["sid"], r["leader_start"], r["boot"])
                for r in self.db.execute("SELECT * FROM engine_sessions").fetchall()]

    # -- internals --------------------------------------------------------------

    def _by_id_or_name(self, table: str, ref: str) -> sqlite3.Row | None:
        """Ids win, though a name can no longer be shaped like one (store/ids.py)."""
        row = self.db.execute(f"SELECT * FROM {table} WHERE id = ?", (ref,)).fetchone()
        return row or self.db.execute(f"SELECT * FROM {table} WHERE name = ?",
                                      (ref,)).fetchone()

    def _require(self, ref: str) -> ConfigEntry:
        entry = self.get(ref)
        if entry is None:
            raise KeyError(f"no configuration {ref!r}")
        return entry

    def _entry(self, row: sqlite3.Row) -> ConfigEntry:
        last = self.db.execute(
            "SELECT * FROM runs WHERE config_id = ? ORDER BY started_at DESC, rowid DESC"
            " LIMIT 1", (row["id"],)).fetchone()
        total = self.db.execute(
            "SELECT COUNT(*) c, SUM(became_ready) ok FROM runs WHERE config_id = ?",
            (row["id"],)).fetchone()
        if (total["ok"] or 0) == 0:
            status = DRAFT
        elif last is not None and not last["became_ready"]:
            # The latest *start* failed. An engine that served and later died is not
            # regressed by this rule -- its run says `died`, which is a different fact.
            status = REGRESSED
        else:
            status = KNOWN_GOOD
        return ConfigEntry(
            id=row["id"], name=row["name"],
            config=EngineConfig.from_doc(row["name"], json.loads(row["doc"])),
            origin=row["origin"], derived_by=row["derived_by"],
            derived_from=row["derived_from"], description=row["description"],
            created_at=row["created_at"], updated_at=row["updated_at"],
            status=status, run_count=total["c"] or 0,
            last_run=None if last is None else self._run(last),
        )

    @staticmethod
    def _run(row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            id=row["id"], config_id=row["config_id"], started_at=row["started_at"],
            outcome=row["outcome"], failure_kind=row["failure_kind"],
            failure_summary=row["failure_summary"],
            startup_seconds=row["startup_seconds"], compile_state=row["compile_state"],
            became_ready=bool(row["became_ready"]),
            facts=json.loads(row["facts"]), fingerprint=json.loads(row["fingerprint"]),
            slot_id=row["slot_id"],
        )

    def __iter__(self) -> Iterator[ConfigEntry]:
        return iter(self.list())
