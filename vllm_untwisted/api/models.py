"""Request and response shapes.

Kept thin. The endpoints accrete against a real client rather than being designed up
front, so these describe what is actually exchanged today and are expected to move.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ConfigDoc(BaseModel):
    #: The map `vllm serve --config` takes, `model` included.
    options: dict[str, Any]
    env: dict[str, str] = Field(default_factory=dict)
    launcher: list[str] = Field(default_factory=lambda: ["vllm", "serve"])


class ConfigIn(BaseModel):
    name: str
    description: str | None = None
    #: Where it came from. Defaults to authored; set when restoring an export, so a
    #: restore keeps what the original said rather than claiming everything was typed in.
    origin: Literal["authored", "imported", "derived"] = "authored"
    options: dict[str, Any]
    env: dict[str, str] = Field(default_factory=dict)
    launcher: list[str] = Field(default_factory=lambda: ["vllm", "serve"])


class YamlIn(BaseModel):
    #: A vLLM config file's contents, replacing what a configuration holds.
    content: str


class ImportYamlIn(BaseModel):
    #: A vLLM config file's contents, as for `ImportShIn`: the manager cannot read the
    #: caller's files, and reading the format stays in one place.
    name: str
    content: str
    description: str | None = None


class ConfigOut(BaseModel):
    id: str
    name: str
    status: str
    origin: str
    description: str | None
    run_count: int
    created_at: str
    #: The configuration as a vLLM config file, environment in its header comments --
    #: what a person would paste, and exactly what the engine is handed.
    rendered: str
    doc: ConfigDoc


class RunOut(BaseModel):
    id: str
    started_at: str
    outcome: str
    became_ready: bool
    failure_kind: str | None
    failure_summary: str | None = None
    startup_seconds: float | None
    compile_state: str | None
    facts: dict[str, str]
    fingerprint: dict[str, str]


class FindingOut(BaseModel):
    rule: str
    severity: str
    message: str


class RenameIn(BaseModel):
    name: str


class ImportShIn(BaseModel):
    #: The client reads the file and sends its contents: in a container the manager
    #: cannot see the caller's filesystem, and parsing stays server-side so there is one
    #: implementation of it.
    filename: str
    content: str
    #: Report what would be added without storing it.
    dry_run: bool = False


class ImportShOut(BaseModel):
    added: list[str]
    skipped: list[str]
    warnings: list[str]


class StartIn(BaseModel):
    #: A configuration to start; or name an intent instead, which runs its own.
    ref: str | None = None
    intent: str | None = None
    #: A slot to start it in. Otherwise the smallest free one that fits.
    slot: str | None = None


class EngineOut(BaseModel):
    #: This engine's id, which is its run's.
    id: str
    state: str
    config: str | None = None
    config_id: str | None = None
    port: int | None = None
    pid: int | None = None
    startup_seconds: float | None = None
    compile_state: str | None = None
    failure_kind: str | None = None
    failure_summary: str | None = None
    facts: dict[str, str] = Field(default_factory=dict)
    reclaimed_shm: list[str] = Field(default_factory=list)
    slot: str | None = None
    intent: str | None = None
    in_flight: int = 0
    idle_seconds: float = 0.0
    #: Started by a fit to be measured: no request reaches it.
    trial: bool = False
    #: The default model kept hot and not yet asked for: anything may take its slot.
    standby: bool = False
    #: What it waits to have downloaded before it starts: repo@revision.
    downloading: str | None = None
    #: Under WSL: the plugin's line saying Windows is paging its VRAM to host RAM, while it
    #: is -- slow, not failing.
    paging: str | None = None
    #: What it holds, as last sampled: GiB of each card by UUID (`vram`, measured or its
    #: budget, `vram_source`) and of host RAM (`host_gib`).
    resources: dict = Field(default_factory=dict)
    #: The modes its intent exposes, as clients name them.
    intent_modes: list[str] = Field(default_factory=list)
    #: What it was started with, of what says what it is: the model, its revision, its KV
    #: type and context, its sequences, its share of its cards, its host allowance.
    launched: dict = Field(default_factory=dict)
    #: The file it was started with, as `vllm serve --config` takes it, and the command.
    config_yaml: str | None = None
    command: str | None = None


class SlotIn(BaseModel):
    """A slot: a share of some like cards, named by UUID (`devices`, `share`) -- or, as
    before slots named cards, by index and GiB a card (`gpus`, `vram_gib`)."""
    name: str
    devices: list[str] | None = None
    share: float | None = None
    gpus: list[int] | None = None
    vram_gib: float | None = None
    description: str | None = None
    #: An engine takes any one of the cards, not all: single-card engines over like cards.
    any_of: bool = False


class SlotPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = None
    devices: list[str] | None = None
    share: float | None = None
    description: str | None = None
    any_of: bool | None = None


class SlotOut(BaseModel):
    id: str
    name: str
    #: Today's indices, and the budget on each card -- the share of its space.
    gpus: list[int]
    vram_gib: float
    description: str | None
    devices: list[str] = []
    share: float | None = None
    #: Why it cannot be used now, if it cannot.
    unusable: str | None = None
    #: Engines running in it now.
    engines: int = 0
    #: An engine takes any one of its cards (`gpus`: those here now), not all of them.
    any_of: bool = False


class ModeIn(BaseModel):
    #: The catalogue mode, by id or by its name within the intent's base model.
    mode: str
    #: What follows the colon in `handle:mode`; the mode's name if not given.
    as_: str | None = Field(default=None, alias="as")


class AtLeast(BaseModel):
    model_config = ConfigDict(extra="forbid")
    context: int = 32768
    sequences: int = 1
    kv_reserve: float = 1.0
    #: LoRAs one batch may mix (`max_loras`).
    loras: int = 1


class AtMost(BaseModel):
    model_config = ConfigDict(extra="forbid")
    slowdown: float = 0.10


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tools: bool = False
    reasoning: bool = False
    vision: bool = False
    max_pixels: int | None = None


class Offload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gib: float = 0.0
    families: list[str] = Field(default_factory=list)


class Speculator(BaseModel):
    model_config = ConfigDict(extra="forbid")
    method: str | None = None
    #: The drafter's repo; None for a head of the model's own (MTP, DFly).
    model: str | None = None
    #: Draft tokens; None for the catalogue's.
    tokens: int | None = None


class RequirementsIn(BaseModel):
    """What an intent needs (`requirements.py`): floors and ceilings that must hold, values
    ruled out, and what to maximize above the bounds, in order."""
    #: An unknown field is refused rather than dropped: a client stating `context` in
    #: the flat shape of before would otherwise get the default without a word.
    model_config = ConfigDict(extra="forbid")

    quant: str
    revision: str = "main"
    at_least: AtLeast = Field(default_factory=AtLeast)
    at_most: AtMost = Field(default_factory=AtMost)
    exclude: dict[str, list[str]] = Field(default_factory=dict)
    prefer: list[str] = Field(default_factory=lambda: ["kv_precision"])
    features: Features = Field(default_factory=Features)
    offload: Offload = Field(default_factory=Offload)
    #: A rule choosing the quant, rather than `quant` and `revision` exactly (requirements.py).
    select: dict | None = None
    #: How much a slot may shrink, as a share of its budget, and its fit run degraded.
    degraded: float = 0.0
    #: The VRAM a slot must offer in all for the intent to be fitted or run there; 0 any.
    min_slot_gib: float = 0.0
    #: The band a fit holds steady within, of the slowdown allowed (`requirements.py`).
    steady_slowdown: float = 0.02
    #: A catalogue speculator, and a draft length other than its own; None for none.
    speculator: Speculator | None = None
    #: The fit chooses the speculator, none among them; only beside no `speculator`.
    choose_speculator: bool = False
    #: What to reach for, in order (`priorities.py`); left out for what the bounds and order
    #: above say.
    priorities: list[dict] | None = None
    #: The least context a fit is kept with; None for the intent's use's.
    floor_context: int | None = None


class OutputIn(BaseModel):
    """The longest reply a harness is told to expect (`/model/info`): a share of the
    context, at most a cap of tokens. Either left out is the box's (settings `output_*`)."""
    share: float | None = None
    cap: int | None = None


class IntentIn(BaseModel):
    name: str
    #: Supplied, never derived from the name: the person typing it into clients is the
    #: one who knows what will be recognizable there.
    handle: str
    #: Linked by hand: an override of rendering, and until fitted the only way to run.
    configuration: str | None = None
    requirements: RequirementsIn | None = None
    description: str | None = None
    idle_release_minutes: float | None = None
    #: The catalogue's base model, by id or repository id. Needed for modes.
    model: str | None = None
    modes: list[ModeIn] = Field(default_factory=list)
    output: OutputIn | None = None


class IntentPatch(BaseModel):
    name: str | None = None
    description: str | None = None
    configuration: str | None = None
    idle_release_minutes: float | None = None
    model: str | None = None
    #: Replaces the intent's modes.
    modes: list[ModeIn] | None = None
    #: Replaces the intent's requirements; null clears them.
    requirements: RequirementsIn | None = None
    #: Replaces the intent's output budget; null returns it to the box's.
    output: OutputIn | None = None
    #: Set to change the handle; the old one is retired unless `keep_old` is "alias".
    handle: str | None = None
    keep_old: Literal["retired", "alias"] = "retired"


class FormerHandle(BaseModel):
    handle: str
    kind: str


class IntentOut(BaseModel):
    id: str
    name: str
    handle: str
    configuration_id: str | None
    configuration: str | None
    description: str | None
    idle_release_minutes: float | None
    origin: str
    former_handles: list[FormerHandle]
    model: str | None = None
    #: Each as {"id", "mode", "as"}: the catalogue mode and what clients send for it.
    modes: list[dict] = Field(default_factory=list)
    requirements: dict | None = None
    #: Its own output budget, {"share", "cap"} as given; null for the box's.
    output: dict | None = None
    #: What it runs, and where: each fitted slot with its configuration, or the one linked
    #: by hand (slot None: wherever it fits), which overrides its fits.
    runs: list[dict] = Field(default_factory=list)


class DevicePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    #: How much of the card is the appliance's to share out, GiB; null for all of it.
    capacity_gib: float | None


class WatchResetIn(BaseModel):
    #: One card's history, or every card's.
    uuid: str | None = None


class ApproveIn(BaseModel):
    """One update, as reviewed: its component's key, and the commit the check found."""
    model_config = ConfigDict(extra="forbid")
    key: str
    commit: str = ""


class HubTemplateIn(BaseModel):
    """Whether a browsed LoRA's mode runs the template its adapter brings."""
    model_config = ConfigDict(extra="forbid")
    model: str
    repo: str
    on: bool


class DownloadIn(BaseModel):
    repo: str
    revision: str = "main"


class SurveyIn(BaseModel):
    """What a guider asks of a slot before there is an intent: a model, what it needs to
    start at all, and where."""
    model: str
    requirements: RequirementsIn
    #: A slot, by name or id; the box's first if left out.
    slot: str | None = None
    #: The catalogue modes it would expose, by id or name: their adapters take VRAM, so a
    #: survey measures with them as the intent's engine would run.
    modes: list[str] = Field(default_factory=list)


class EvaluateIn(BaseModel):
    """Bounds and priorities to judge a survey's grid by."""
    model_config = ConfigDict(extra="forbid")

    at_least: AtLeast = Field(default_factory=AtLeast)
    at_most: AtMost = Field(default_factory=AtMost)
    exclude: dict[str, list[str]] = Field(default_factory=dict)
    prefer: list[str] = Field(default_factory=lambda: ["kv_precision"])
    #: The shortest context to show, below the floor; a quarter of the floor if left out.
    display_floor: int | None = None
    #: With a survey of a quant rule: the rule now, which allows a subset of the quants
    #: surveyed -- a survey resolves the broadest -- and quants to keep to (`Variant.key`).
    select: dict | None = None
    quants: list[str] | None = None
    #: An intent's list of priorities, and its context floor: the grid chosen from by it, not
    #: the bounds above (`docs/design/priorities.md`).
    priorities: list[dict] | None = None
    floor_context: int | None = None


class SelectIn(BaseModel):
    """A quant rule to resolve against a base model's quants (`selection.py`)."""
    model_config = ConfigDict(extra="forbid")

    model: str
    #: The quant whose revisions a rule by bits chooses among.
    quant: str | None = None
    select: dict


class FitIn(BaseModel):
    #: One slot, by name or id; every slot if left out.
    slot: str | None = None
    #: Slots, by name or id, to leave out of "every slot".
    exclude_slots: list[str] = Field(default_factory=list)
    #: Only these slots, by name or id: what "fit all" queues for a stale fit.
    slots: list[str] | None = None
    #: Try at most this many candidates a slot for its first measurement.
    limit: int | None = None
    #: Starts a slot may spend confirming predictions, beyond its first measurement.
    confirms: int | None = None
    #: Measure one point a slot and predict the rest, keeping nothing: what the slot can
    #: do, as `fit.points` events.
    survey: bool = False


class RenderSaveIn(BaseModel):
    #: The slot to render for.
    slot: str
    #: The configuration's name.
    name: str
    #: Also make it the intent's configuration, so it runs until a fitted one replaces it.
    link: bool = False
    #: Keep it even if the estimate says it does not fit -- the estimate ranks, it does not
    #: decide, and starting it is how to find out.
    force: bool = False


class SuiteItemIn(BaseModel):
    #: An intent, by id, name or handle.
    intent: str
    #: Slots by name; every slot if left out.
    slots: list[str] | None = None


class SuiteIn(BaseModel):
    items: list[SuiteItemIn]


class IncompleteIn(BaseModel):
    #: A repo whose stopped downloads' leftovers to take out, and its kind.
    repo: str
    kind: str | None = "model"


class HfTokenIn(BaseModel):
    #: A Hugging Face token for downloads; null or empty takes it away.
    token: str | None = None


class ListPreviewIn(BaseModel):
    """A list of priorities, and a context floor, to choose from an intent's fits again by:
    an edit not yet saved, said against what each slot's fit predicted."""
    priorities: list[dict]
    floor_context: int | None = None
