"""What an engine reads from the hub: each repo, the commit it is held to, and which of its
files.

"A fit uses this quant at this revision" stopped being the whole of it. An engine now reads
the quant's weights and tokenizer but not its template; the base model's template and
generation config but nothing else of its repo; an adapter's directory, not the dozen trials
beside it; a draft model; another revision's n-gram tables. Each of those is a **component**:
a repo, the branch it follows on the hub, the commit it is held to (`pins.py`), and the files
of it that are read. Updates are checked, reviewed and approved per component
(`docs/design/catalogue.md`, "Every update is approved"), and a change upstream is an update
only where it touches a file that is read.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field, replace
from pathlib import Path

from vllm_untwisted import adapters, ngram_share, pins

#: What a change to which is no change to what an engine reads.
DOCS = ("README*", "*/README*", "LICENSE*", "*/LICENSE*", ".gitattributes", "*.md",
        "*.png", "*.jpg", "*.jpeg", "*.gif", "*.svg", ".eval_results/*")

#: A quant's files an engine does not read when the base model's are used in their place
#: (`Manager._base_template`).
OVERRIDDEN = ("chat_template.jinja", "chat_template.json", "generation_config.json")

#: What a tokenizer named apart from the model is made of.
TOKENIZER_FILES = ("tokenizer*", "special_tokens_map.json", "added_tokens.json", "vocab*",
                   "merges.txt", "tekken.json", "tiktoken.model", "*.tiktoken")

#: An adapter's own files, relative to its directory (`hub_fetch.ADAPTER_FILES`).
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin",
                 "tokenizer*", "special_tokens_map.json", "added_tokens.json")

#: What approving a component's update moves: the branch's pin, a template's pin, a hub
#: LoRA's revision -- or nothing, where the catalogue itself names the commit.
TARGETS = ("ref", "template", "hub_lora", "fixed")


@dataclass
class Component:
    #: Stable across checks: what an approval names.
    key: str
    #: weights, tables, draft, tokenizer, base_template, template, lora.
    kind: str
    repo: str
    #: The branch it follows on the hub.
    ref: str
    #: The commit it is held to; None where nothing has been fetched yet.
    commit: str | None
    #: What of the repo is read, and what of that is not.
    files: tuple[str, ...]
    ignore: tuple[str, ...] = ()
    used_by: list[str] = field(default_factory=list)
    #: Whether a change to it can change what a fit measured: weights, tables, drafts.
    weights: bool = False
    target: str = "ref"
    #: The catalogue entry a target names: the template pinned, the LoRA moved.
    entry: str | None = None

    def reads(self, path: str) -> bool:
        return any(fnmatch.fnmatch(path, f) for f in self.files) and \
            not any(fnmatch.fnmatch(path, i) for i in self.ignore)


def mistral_tokenizer(config) -> bool:
    """Whether vLLM will read this model with its Mistral tokenizer: asked for, or chosen by
    vLLM itself for a repo with Mistral's own weights and tokenizer files in it
    (`resolve_tokenizer_args`). That tokenizer lays out the conversation in mistral_common's
    code, in the engine's own environment, and refuses a template."""
    mode = config.option("tokenizer_mode")
    if mode is not None and mode != "auto":
        return mode == "mistral"
    model = config.option("model")
    if not isinstance(model, str) or not model:
        return False
    local = Path(model) if Path(model).is_dir() else \
        adapters.snapshot(model, str(config.option("revision") or "main"))
    return local is not None and any(local.glob("consolidated*.safetensors")) and \
        ((local / "tekken.json").is_file() or any(local.glob("tokenizer.model.v*")))


def quant_trusted(store, intent, config) -> tuple[object | None, bool]:
    """The intent's base model, and whether the catalogue trusts the quant this config
    serves with its own template -- `trust_quant_template`, on the model or the quant."""
    base = store.get_entry(intent.model_id) if intent is not None and intent.model_id else None
    if base is None:
        return None, False
    repo = config.option("model")
    quant = next((q for q in store.catalogue(kind="quant", parent=base.id)
                  if q.doc.get("repo") == repo), None)
    return base, bool(base.doc.get("trust_quant_template")
                      or (quant is not None and quant.doc.get("trust_quant_template")))


def base_template_used(store, intent, config) -> object | None:
    """The base model whose template and generation config this engine reads in place of
    the quant's, if it does (`Manager._base_template`)."""
    base, trusted = quant_trusted(store, intent, config)
    if base is None or trusted or config.option("chat_template") is not None:
        return None
    return None if mistral_tokenizer(config) else base


def _ref(revision: str | None) -> str:
    """The branch a revision follows: a commit follows the default branch."""
    return "main" if not revision or pins.is_commit(revision) else revision


def of(store, intent, config, name: str) -> list[Component]:
    """What an engine for `intent` running `config` reads, each component held where it is."""
    out: list[Component] = []
    model = config.option("model")
    base = base_template_used(store, intent, config) if intent is not None else None
    if isinstance(model, str) and model and not Path(model).is_dir():
        ref = str(config.option("revision") or "main")
        table = config.env.get(ngram_share.ENV)
        out.append(Component(
            f"weights:{model}@{ref}", "weights", model, ref, pins.held(store, model, ref),
            ("*",), DOCS + (OVERRIDDEN if base is not None else ())
            + ((ngram_share.NGRAM_FILE,) if table else ()), [name], weights=True))
        if table:
            out.append(Component(f"tables:{model}@{table}", "tables", model, table,
                                 pins.held(store, model, table), (ngram_share.NGRAM_FILE,),
                                 (), [f"{name} (its n-gram tables)"], weights=True))
    tokenizer = config.option("tokenizer")
    if isinstance(tokenizer, str) and tokenizer != model and not Path(tokenizer).is_dir():
        ref = str(config.option("tokenizer_revision") or "main")
        out.append(Component(f"tokenizer:{tokenizer}@{ref}", "tokenizer", tokenizer, ref,
                             pins.held(store, tokenizer, ref), TOKENIZER_FILES, (), [name]))
    spec = config.option("speculative_config")
    draft = spec.get("model") if isinstance(spec, dict) else None
    if isinstance(draft, str) and draft != model and not Path(draft).is_dir():
        ref = str(spec.get("revision") or "main")
        out.append(Component(f"draft:{draft}@{ref}", "draft", draft, ref,
                             pins.held(store, draft, ref), ("*",), DOCS, [name], weights=True))
    if intent is None:
        return out
    if base is not None:
        pin = store.template_pin(base.id)
        path = (pin or {}).get("path") or base.doc.get("base_template_path") or "chat_template.jinja"
        out.append(Component(f"base_template:{base.id}", "base_template", base.name, "main",
                             (pin or {}).get("revision"), (path, "generation_config.json"), (),
                             [intent.name], target="template", entry=base.id))
    for link in intent.modes:
        mode = store.get_entry(link.mode_id)
        if mode is None:
            continue
        if (tid := mode.doc.get("chat_template")) and (t := store.get_entry(tid)) is not None \
                and t.doc.get("type") == "hf_repo":
            pin = store.template_pin(t.id)
            out.append(Component(
                f"template:{t.id}", "template", t.doc["repo"], _ref(t.doc.get("revision")),
                (pin or {}).get("revision") or t.doc.get("revision"),
                (t.doc.get("path") or "chat_template.jinja",), (),
                [f"{intent.name}:{link.as_ or mode.name}"], target="template", entry=t.id))
        if (lid := mode.doc.get("lora")) and (l := store.get_entry(lid)) is not None:
            revision = l.doc.get("revision")
            prefix = f"{l.doc['path']}/" if l.doc.get("path") else ""
            target = ("ref" if not pins.is_commit(revision)
                      else "hub_lora" if l.origin == "hub" else "fixed")
            out.append(Component(
                f"lora:{l.id}", "lora", l.doc["repo"], _ref(revision),
                pins.lora(store, l.doc).get("revision") if target == "ref" else revision,
                tuple(prefix + f for f in ADAPTER_FILES), (),
                [f"{intent.name}:{link.as_ or mode.name}"], target=target, entry=l.id))
    return out


def in_use(store) -> list[Component]:
    """Every component something that runs reads -- an intent's configuration linked by
    hand, or one a fit keeps -- merged by key, with everything that reads each."""
    pairs = []
    for intent in store.intents():
        if intent.configuration_id:
            pairs.append((intent, intent.configuration_id))
    for f in store.fits():
        if f.config_id:
            pairs.append((store.get_intent(f.intent_id), f.config_id))
    merged: dict[str, Component] = {}
    for intent, config_id in pairs:
        entry = store.get(config_id)
        if entry is None:
            continue
        for c in of(store, intent, entry.config, entry.name):
            have = merged.get(c.key)
            if have is None:
                merged[c.key] = c
                continue
            # Read by one engine and not by another is read.
            merged[c.key] = replace(have, used_by=have.used_by + [u for u in c.used_by
                                                                  if u not in have.used_by],
                                    ignore=tuple(i for i in have.ignore if i in c.ignore))
    return list(merged.values())
