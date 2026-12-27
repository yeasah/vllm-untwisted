"""What each model can do, said where harnesses look for it.

`/v1/models` names models and little else: not whether one calls tools, sees images or
reasons, nor how long its replies may be -- all of which a harness has to be told by hand,
and is usually told wrong. LiteLLM answers it with `/model/info` (also `/v1/model/info`), and
harnesses read that: Roo Code and OpenCode natively, the Copilot Chat LiteLLM extension, pi
and OpenCode plugins. So the router answers it too, in LiteLLM's shape, from what the
appliance knows -- the configuration an intent runs, its context, the reasoning efforts its
rendering distinguishes (`efforts.py`) -- and puts the few fields LiteLLM also lists inline
on `/v1/models` entries there as well (`docs/design/router.md`, "What each model can do").

Each harness reads its own subset, so every field one of them reads is filled where it is
known and left out where it is not: a field left out is one the harness guesses, which is
better than one stated wrongly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vllm_untwisted.effort_probe import LEVELS
from vllm_untwisted.efforts import Efforts

#: Clients that read `max_input_tokens` as the prompt's budget alone, beside the reply's,
#: by the start of their User-Agent. Most -- Roo Code, OpenCode, pi -- read it as the
#: context, the reply included, and keep room for the reply inside it; told the context
#: less the reply, they would keep that room twice. These send `max_tokens` as the reply's
#: whole budget on every request, so a prompt as long as the context would be refused by
#: vLLM, which allows prompt and reply together no more than the context. Told the context
#: less the reply, nothing of it goes unused: the rest is the reply's.
#:
#: - `litellm-vscode-chat/`: the LiteLLM provider for GitHub Copilot Chat
#:   (Vivswan/litellm-vscode-chat): `deriveTokenConstraints` takes a reported
#:   `max_input_tokens` as the input budget as is, and `resolveMaxTokens` sends the reported
#:   `max_output_tokens` on each request. Copilot shows the two summed.
INPUT_BUDGET_AGENTS = ("litellm-vscode-chat/",)

#: Every endpoint a model is served on through the router.
ENDPOINTS = ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses")

#: Chat completion parameters vLLM takes, whatever the model.
OPENAI_PARAMS = ("temperature", "top_p", "max_tokens", "max_completion_tokens", "stop",
                 "stream", "stream_options", "n", "presence_penalty", "frequency_penalty",
                 "seed", "logprobs", "top_logprobs", "logit_bias", "response_format", "user")

#: LiteLLM's name for a vLLM it relays to, which is what this is.
PROVIDER = "hosted_vllm"


@dataclass(frozen=True, slots=True)
class Served:
    """What one model, as a client names it, is served with."""
    #: The context in force or to be, None if not known yet.
    context: int | None
    tools: bool
    vision: bool
    #: Whether the engine separates reasoning from the reply (a reasoning parser).
    reasoning: bool
    #: What its rendering makes of reasoning efforts, None if not measured yet.
    efforts: Efforts | None
    #: The effort applied when a request names none (a mode's), over the rendering's own.
    default_effort: str | None
    endpoints: Sequence[str] = ENDPOINTS


def output_budget(context: int, share: float, cap: int) -> int:
    """The longest reply a harness is told to expect: a share of the context, at most the
    cap -- and at least one token."""
    return max(1, min(cap, int(context * share)))


def input_budget(context: int, output: int, user_agent: str | None) -> int:
    """`max_input_tokens` for the client asking (`INPUT_BUDGET_AGENTS`)."""
    if user_agent and user_agent.startswith(INPUT_BUDGET_AGENTS):
        return max(1, context - output)
    return context


def _efforts(served: Served) -> dict:
    """The reasoning fields: whether it reasons, the efforts it distinguishes -- as a list
    and as LiteLLM's flag per effort, since harnesses read one or the other -- its default,
    and whether thinking can be turned off."""
    found = served.efforts
    if not served.reasoning:
        return {"supports_reasoning": False}
    if found is None or found.refused:
        return {"supports_reasoning": True}
    if not found.levels and not found.always_on:
        return {"supports_reasoning": False}
    default = served.default_effort or found.default
    if default is not None and default not in found.levels:
        # A mode's default the rendering refuses is sent as what it is rewritten to.
        default = found.rewrite.get(default, found.default)
    return {"supports_reasoning": True,
            "reasoning_effort_levels": list(found.levels),
            **{f"supports_{level}_reasoning_effort": level in found.levels
               for level in LEVELS},
            **({"default_reasoning_effort": default} if default in found.levels else {}),
            "thinking_always_on": found.always_on}


def limits(served: Served, share: float, cap: int, user_agent: str | None) -> dict:
    """Token limits, where the context is known."""
    if not served.context:
        return {}
    output = output_budget(served.context, share, cap)
    return {"max_input_tokens": input_budget(served.context, output, user_agent),
            "max_output_tokens": output}


def entry(name: str, served: Served, *, share: float, cap: int,
          user_agent: str | None) -> dict:
    """One model's `/model/info` entry, in LiteLLM's shape."""
    sized = limits(served, share, cap, user_agent)
    reasoning = _efforts(served)
    params = [*OPENAI_PARAMS,
              *(("tools", "tool_choice", "parallel_tool_calls") if served.tools else ()),
              *(("reasoning_effort",) if reasoning.get("reasoning_effort_levels") else ())]
    info = {"id": name, "key": name, "mode": "chat", "litellm_provider": PROVIDER,
            **sized,
            # LiteLLM's `max_tokens` here is the reply's limit.
            **({"max_tokens": sized["max_output_tokens"]} if sized else {}),
            "supports_function_calling": served.tools, "supports_tool_choice": served.tools,
            "supports_vision": served.vision, **reasoning,
            "supported_openai_params": params, "supported_endpoints": list(served.endpoints)}
    return {"model_name": name, "litellm_params": {"model": f"{PROVIDER}/{name}"},
            "model_info": info}


def inline(served: Served, *, share: float, cap: int, user_agent: str | None) -> dict:
    """The fields LiteLLM lists on a `/v1/models` entry, which some harnesses read there:
    its mode, limits and endpoints -- and OpenRouter's input modalities, which others do."""
    return {"mode": "chat", **limits(served, share, cap, user_agent),
            "supported_endpoints": list(served.endpoints),
            "architecture": {"input_modalities": ["text", "image"] if served.vision
                             else ["text"]}}


def vision_served(options: Mapping, multimodal: bool | None) -> bool:
    """Whether a configuration serves images: a checkpoint that takes them, not started
    for text alone. Unknown facts are read from whether it sizes images at all."""
    if options.get("language_model_only"):
        return False
    if multimodal is not None:
        return multimodal
    return bool(options.get("mm_processor_kwargs") or options.get("limit_mm_per_prompt"))
