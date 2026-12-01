"""Load the shipped catalogue into the store.

The shipped file (`models.yaml` beside this) is written by people and refers by name; the
store holds ids. Loading is where one becomes the other (`docs/design.md`, "Identity"):
each entry keeps its id across reloads by natural key, a rename listed in `renamed_from`
moves it, and an entry gone from the file is withdrawn rather than deleted. A reference
that does not resolve fails the load loudly rather than storing half an entry.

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


@dataclass
class Loaded:
    models: int = 0
    entries: int = 0
    withdrawn: list[str] = field(default_factory=list)


def load_shipped(store: Store, path: Path = SHIPPED) -> Loaded:
    doc = yaml.safe_load(path.read_text())
    result = Loaded()
    kept: set[str] = set()
    for model in doc.get("models", []):
        body = _body(model, "model")
        model_id = store.upsert_shipped(
            "model", "", model["model"], body, model.get("description"),
            model.get("renamed_from", ()))
        kept.add(model_id)
        result.models += 1
        names: dict[str, dict[str, str]] = {}
        for plural, kind in KINDS.items():
            if kind == "mode":
                continue
            for entry in model.get(plural, []):
                eid = store.upsert_shipped(kind, model_id, entry["name"], _body(entry, "name"),
                                           entry.get("description"),
                                           entry.get("renamed_from", ()))
                names.setdefault(kind, {})[entry["name"]] = eid
                kept.add(eid)
                result.entries += 1
        for entry in model.get("modes", []):
            body = _body(entry, "name")
            for field_name, kind in MODE_REFERENCES.items():
                ref = body.pop(field_name, None)
                if ref is None:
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
    result.withdrawn = store.withdraw_shipped(kept)
    store.commit()
    return result


def _body(entry: dict, key: str) -> dict:
    """The entry without what identifies or describes it, and without its children."""
    return {k: v for k, v in entry.items()
            if k not in (key, "description", "renamed_from", *KINDS)}
