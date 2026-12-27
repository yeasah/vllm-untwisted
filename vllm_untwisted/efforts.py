"""The reasoning efforts a configuration actually distinguishes, worked out by rendering.

Which efforts a model takes is not on its card, and often not in any one place: Inkling's
template maps seven efforts onto numbers it tells the model; Qwen4's Jinja template takes
`off`, `low`, `high` and `xhigh` and refuses the rest -- `medium`, every harness's default,
included -- and its native encoder, which the EXL3 quant cannot use, spells `off` as `none`;
a mode's template can add efforts its model never had. So none of it is written down here
or in the catalogue (`docs/design/catalogue.md`, "What the catalogue is for"): it is
measured, by rendering a conversation at each effort through vLLM's own request path
(`effort_probe.py`) and comparing the token ids. Two efforts that render the same are one
effort under two names; an effort the renderer refuses is not one this configuration has.

From that come what a harness is told -- the efforts, as one name per distinct rendering,
in order, and which is the default -- and what the router does with a request for an
effort the configuration does not have: the nearest one it does, rather than a 400.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from vllm_untwisted import effort_probe, engine_env
from vllm_untwisted.effort_probe import LEVELS

#: A rewrite target meaning "thinking off by the template variable", for a configuration
#: whose renderer refuses `none` but switches thinking with `enable_thinking`.
OFF = "thinking_off"

#: Which name a group of efforts that render the same is given, first first. Any keeps the
#: groups in order; these are the ones harnesses most often send.
PREFERRED = ("high", "medium", "low")

#: Options that size or place an engine and do not change how a conversation is rendered:
#: left out of what a probe is cached by, so the same model sized for two slots is probed
#: once. Leaving one in only costs a probe; leaving out one that matters would serve a
#: stale answer, so this lists only the plainly irrelevant.
SIZING = frozenset({
    "gpu_memory_utilization", "max_num_seqs", "max_num_batched_tokens", "max_model_len",
    "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
    "kv_cache_dtype", "cpu_offload_gb", "cpu_offload_params", "swap_space", "block_size",
    "enforce_eager", "compilation_config", "cudagraph_capture_sizes", "speculative_config",
    "enable_prefix_caching", "enable_chunked_prefill", "max_loras", "max_lora_rank",
    "max_cpu_loras", "served_model_name", "mm_processor_cache_gb",
})


@dataclass(frozen=True, slots=True)
class Efforts:
    """What one configuration's rendering, with one template, makes of reasoning efforts."""
    #: The efforts it distinguishes, one name for each distinct rendering, least first;
    #: empty where reasoning cannot be adjusted at all.
    levels: tuple[str, ...] = ()
    #: The effort a request that says nothing gets, as named in `levels`; None if that
    #: rendering is none of them.
    default: str | None = None
    #: What a request for an effort it refuses is sent as instead: another effort, or `OFF`.
    rewrite: Mapping[str, str] = field(default_factory=dict)
    #: Whether nothing turns thinking off -- no effort and no template variable.
    always_on: bool = False
    #: Why nothing renders at all, if nothing does: a configuration that cannot answer a
    #: chat request, whatever it is asked.
    refused: str | None = None


def derive(renders: Mapping[str, Mapping]) -> Efforts:
    """Efforts from what each case rendered to (`effort_probe.CASES`)."""
    ok = {case: r["hash"] for case, r in renders.items() if "hash" in r}
    if "" not in ok:
        why = renders.get("", {}).get("rejected") or "the probe rendered nothing"
        return Efforts(refused=why)
    accepted = [level for level in LEVELS if level in ok]
    groups: dict[str, list[str]] = {}
    for level in accepted:
        groups.setdefault(ok[level], []).append(level)
    # `none` refused, but the template variable turns thinking off, and to something no
    # effort renders: that is this configuration's off, reached by rewriting.
    off_by_variable = ("none" not in ok and "thinking_off" in ok
                       and ok["thinking_off"] not in groups and ok["thinking_off"] != ok[""])
    if off_by_variable:
        groups[ok["thinking_off"]] = ["none"]
    named = {digest: _name(members) for digest, members in groups.items()}
    levels = tuple(sorted(named.values(), key=LEVELS.index)) if len(named) > 1 else ()
    rewrite: dict[str, str] = {}
    for level in LEVELS:
        if level in ok:
            continue
        if level == "none" and off_by_variable:
            rewrite[level] = OFF
        elif (target := _nearest(level, accepted)) is not None:
            rewrite[level] = target
    return Efforts(levels=levels, default=named.get(ok[""]), rewrite=rewrite,
                   always_on="none" not in named.values())


def rewrite_request(doc: dict, path: str, found: Efforts) -> list[str]:
    """Send a request for an effort the configuration refuses as the nearest it has, rather
    than leave the engine to answer 400 -- a harness's default effort is often one a model
    lacks (Qwen4 has no `medium`), and its user did not choose that. What was changed is
    returned, for `x-untwisted-applied`."""
    if path == "/v1/chat/completions":
        holder, name, label = doc, "reasoning_effort", "reasoning_effort"
    elif path == "/v1/responses" and isinstance(doc.get("reasoning"), dict):
        holder, name, label = doc["reasoning"], "effort", "reasoning.effort"
    else:
        return []
    asked = holder.get(name)
    target = found.rewrite.get(asked) if isinstance(asked, str) else None
    if target is None:
        return []
    if target == OFF:
        kwargs = doc.get("chat_template_kwargs") or {}
        if not isinstance(kwargs, dict):
            return []
        del holder[name]
        doc["chat_template_kwargs"] = {"enable_thinking": False, **kwargs}
        return [f"{label}:{asked}->enable_thinking=false"]
    holder[name] = target
    return [f"{label}:{asked}->{target}"]


def _name(members: Sequence[str]) -> str:
    if "none" in members:
        return "none"
    return next((p for p in PREFERRED if p in members), members[0])


def _nearest(level: str, accepted: Sequence[str]) -> str | None:
    """The accepted effort nearest one refused: the next above, else the next below --
    never `none` for an effort that asked for thinking, which would turn it off."""
    at = LEVELS.index(level)
    above = [a for a in accepted if LEVELS.index(a) > at]
    below = [a for a in accepted if LEVELS.index(a) < at and a != "none"]
    if above:
        return above[0]
    return below[-1] if below else None


def key(options: Mapping, env: Mapping[str, str], pins: Mapping[str, str | None],
        software: Mapping[str, str]) -> str:
    """What a probe's answer depends on, as one key: the configuration less its sizing, its
    environment, the template each case renders with (by its pin's hash), the software
    that renders, and the probe's own schema."""
    doc = {"options": {k: v for k, v in sorted(options.items()) if k not in SIZING},
           "env": dict(sorted(env.items())), "templates": dict(sorted(pins.items())),
           "software": {k: v for k, v in sorted(software.items()) if k.startswith("pkg.")},
           "schema": effort_probe.SCHEMA}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()


async def probe(config_text: str, env: Mapping[str, str], templates: Mapping[str, str | None],
                launcher: Sequence[str], timeout: float = 300.0) -> dict:
    """Render each case with each template (None: the configuration's own), in the engine's
    environment."""
    return await engine_env.run(effort_probe.__file__,
                                {"config": config_text, "env": dict(env),
                                 "templates": dict(templates), "timeout": timeout},
                                launcher, timeout=timeout + 60)


def from_stored(result: Mapping | None) -> dict[str, Efforts] | None:
    """Each template's efforts from a stored probe, or None for none, or one of another
    shape."""
    if not result or result.get("schema") != effort_probe.SCHEMA:
        return None
    return {template: derive(renders) for template, renders in result["renders"].items()}
