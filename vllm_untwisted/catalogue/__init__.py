"""Load the shipped catalogue into the store.

The shipped file (`models.yaml` beside this) is written by people and refers by name; the
store holds ids. Loading is where one becomes the other (`docs/design/identity.md`, "Identity"):
each entry keeps its id across reloads by natural key, a rename listed in `renamed_from`
moves it, and an entry gone from the file is withdrawn rather than deleted. A reference
that does not resolve fails the load loudly rather than storing half an entry.

**Every LoRA, template and sampling configuration is also a mode**, of its own name, unless
it says `standalone: false`. Writing a bundle to use one item would be two levels where one
does: the simple case -- this adapter, nothing else -- should be the simple thing to ask
for. An explicit mode of the same name wins. Two items of different kinds with the same
name would make the same implicit mode, and neither is guessed at: the clash is reported
and neither is made. Implicit modes are stored like any other, so they keep their ids, and
an item that becomes `standalone: false` withdraws its implicit mode the same way a removed
entry is withdrawn.

**A mode's LoRA, template or sampling configuration may be written inside it**, unnamed,
where it is not wanted on its own (`docs/design/catalogue.md`, "A mode's parts may be
written inside it"): one mode instead of three lists naming each other. It is stored as an
ordinary entry under the mode's name, `standalone: false`.

Idempotent, and cheap enough to run whenever a manager starts: that is how a new image's
catalogue reaches a store that outlived the old one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from vllm_untwisted.store import Store

SHIPPED = Path(__file__).parent / "models.yaml"

#: The file's list names, and the kind each entry is stored as.
KINDS = {"quants": "quant", "loras": "lora", "chat_templates": "chat_template",
         "sampling_configs": "sampling", "modes": "mode"}

#: What a mode may name, by the kind it names.
MODE_REFERENCES = {"lora": "lora", "chat_template": "chat_template",
                   "sampling_config": "sampling"}

#: vLLM's reasoning efforts (`ReasoningEffort`), which a mode's default must be one of.
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


#: The kinds usable on their own as an implicit mode, and the mode field each fills.
IMPLICIT = {"lora": "lora", "chat_template": "chat_template", "sampling": "sampling"}


@dataclass
class Loaded:
    models: int = 0
    entries: int = 0
    withdrawn: list[str] = field(default_factory=list)
    #: Things a person editing the file should hear about, that did not stop the load.
    warnings: list[str] = field(default_factory=list)


#: What a model is positioned for (`use`): the guide's KLD mix (`evals.MIXES`) starts there.
USES = ("agentic", "chat")


def load_shipped(store: Store, path: Path = SHIPPED) -> Loaded:
    doc = yaml.safe_load(path.read_text())
    result = Loaded()
    kept: set[str] = set()
    for model in doc.get("models", []):
        body = _body(model, "model")
        if body.get("use", "chat") not in USES:
            raise ValueError(f"{model['model']}: use {body['use']!r}; a model is for "
                             f"{' or '.join(USES)}")
        vram = body.get("min_vram")
        if vram is not None and (isinstance(vram, bool) or not isinstance(vram, (int, float))
                                 or vram <= 0):
            raise ValueError(f"{model['model']}: min_vram {vram!r} is not a size in GiB")
        _check_template_trust(model["model"], body)
        path = body.get("base_template_path")
        if path is not None and (not isinstance(path, str) or not path.strip()):
            raise ValueError(f"{model['model']}: base_template_path {path!r} is not a path in "
                             f"its repo")
        model_id = store.upsert_shipped(
            "model", "", model["model"], body, model.get("description"),
            model.get("renamed_from", ()))
        kept.add(model_id)
        result.models += 1
        names: dict[str, dict[str, str]] = {}
        standalone: dict[str, list[tuple[str, str]]] = {}  # name -> [(kind, id)]
        for plural, kind in KINDS.items():
            if kind == "mode":
                continue
            for entry in model.get(plural, []):
                if kind == "quant":
                    _check_template_trust(f"{model['model']}: quant {entry['name']!r}", entry)
                eid = store.upsert_shipped(kind, model_id, entry["name"], _body(entry, "name"),
                                           entry.get("description"),
                                           entry.get("renamed_from", ()))
                names.setdefault(kind, {})[entry["name"]] = eid
                if kind in IMPLICIT and entry.get("standalone", True):
                    standalone.setdefault(entry["name"], []).append((kind, eid))
                kept.add(eid)
                result.entries += 1
        for entry in model.get("modes", []):
            body = _body(entry, "name")
            for field_name, kind in MODE_REFERENCES.items():
                ref = body.pop(field_name, None)
                if ref is None:
                    continue
                if isinstance(ref, dict):
                    body[kind] = _inline(store, model, model_id, entry, kind, ref, names)
                    kept.add(body[kind])
                    result.entries += 1
                    continue
                if ref not in names.get(kind, {}):
                    raise ValueError(f"{model['model']}: mode {entry['name']!r} names "
                                     f"{kind} {ref!r}, which it does not have")
                body[kind] = names[kind][ref]
            effort = body.get("default_reasoning")
            if effort is not None and effort not in REASONING_EFFORTS:
                raise ValueError(f"{model['model']}: mode {entry['name']!r} has reasoning "
                                 f"{effort!r}; vLLM takes {', '.join(REASONING_EFFORTS)}")
            eid = store.upsert_shipped("mode", model_id, entry["name"], body,
                                       entry.get("description"),
                                       entry.get("renamed_from", ()))
            kept.add(eid)
            result.entries += 1
        explicit = {entry["name"] for entry in model.get("modes", [])}
        for name, items in standalone.items():
            if name in explicit:
                continue
            if len(items) > 1:
                kinds = " and ".join(kind for kind, _ in items)
                result.warnings.append(
                    f"{model['model']}: the {kinds} named {name!r} would both be the mode "
                    f"{name!r}; neither is offered on its own until one is renamed, or a "
                    f"mode of that name says which is meant")
                continue
            kind, item_id = items[0]
            eid = store.upsert_shipped("mode", model_id, name,
                                       {IMPLICIT[kind]: item_id, "implicit": kind})
            kept.add(eid)
    result.withdrawn = store.withdraw_shipped(kept)
    store.commit()
    return result


def _inline(store: Store, model: dict, model_id: str, mode: dict, kind: str, part: dict,
            names: dict[str, dict[str, str]]) -> str:
    """A part written inside a mode: an entry of its kind under the mode's name and earlier
    names, offered only inside the mode -- so rewriting a named entry inline keeps its id."""
    if "name" in part or "standalone" in part:
        raise ValueError(f"{model['model']}: mode {mode['name']!r} writes its {kind} inline, "
                         f"which takes the mode's name and is never offered alone; it says "
                         f"{'name' if 'name' in part else 'standalone'}")
    if mode["name"] in names.get(kind, {}):
        raise ValueError(f"{model['model']}: mode {mode['name']!r} writes its {kind} inline, "
                         f"and a {kind} named {mode['name']!r} is listed too; name that one "
                         f"in the mode, or drop it")
    return store.upsert_shipped(kind, model_id, mode["name"],
                                {**_body(part, "name"), "standalone": False},
                                part.get("description"), mode.get("renamed_from", ()))


def _check_template_trust(where: str, body: dict) -> None:
    """`trust_quant_template` is a decision to run a quant publisher's template and
    generation config instead of the base model's: said as a boolean, or not at all."""
    value = body.get("trust_quant_template")
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"{where}: trust_quant_template {value!r} is true or false")


def _body(entry: dict, key: str) -> dict:
    """The entry without what identifies or describes it, and without its children."""
    return {k: v for k, v in entry.items()
            if k not in (key, "description", "renamed_from", *KINDS)}
