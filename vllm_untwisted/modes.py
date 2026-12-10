"""What a mode does to a request: its recommendations, as defaults.

A mode bundles what a LoRA or a model is meant to be used with (`docs/design/router.md`, "The
router applies modes"). Sampling and reasoning are **defaults**: applied only where the
client sent nothing, since a client that chose a temperature meant it. The chat template
is the exception and is not handled here -- it is enforced, and lives with the template
gate. The LoRA is not a request field either; it is which model the request names.

Each endpoint takes its own subset. Applying a field an endpoint does not take would at
best be ignored and at worst mean something else, so each is listed where it applies.
"""

from __future__ import annotations

#: Sampling fields a mode can set, by the endpoints that take them.
SAMPLING_FIELDS = {
    "/v1/chat/completions": ("temperature", "top_p", "top_k", "min_p", "presence_penalty",
                             "frequency_penalty", "repetition_penalty"),
    "/v1/completions": ("temperature", "top_p", "top_k", "min_p", "presence_penalty",
                        "frequency_penalty", "repetition_penalty"),
    "/v1/responses": ("temperature", "top_p"),
    "/v1/messages": ("temperature", "top_p", "top_k"),
}


def apply(doc: dict, path: str, *, sampling: dict | None = None,
          reasoning: str | None = None) -> list[str]:
    """Fill a mode's defaults into a request document; return the fields it set."""
    applied: list[str] = []
    for field in SAMPLING_FIELDS.get(path, ()):
        if sampling is not None and field in sampling and field not in doc:
            doc[field] = sampling[field]
            applied.append(field)
    if reasoning is not None:
        applied += _reasoning(doc, path, reasoning)
    return applied


def _reasoning(doc: dict, path: str, effort: str) -> list[str]:
    """A default reasoning level, unless the client said anything about reasoning.

    Chat completions take `reasoning_effort`, which vLLM also turns into the template's
    `enable_thinking` -- so a client that set `enable_thinking` itself has spoken too. The
    Responses API nests it as `reasoning.effort`. Other endpoints have their own notions,
    which are not guessed at.
    """
    if path == "/v1/chat/completions":
        kwargs = doc.get("chat_template_kwargs") or {}
        if "reasoning_effort" not in doc and "enable_thinking" not in kwargs:
            doc["reasoning_effort"] = effort
            return ["reasoning_effort"]
    elif path == "/v1/responses":
        reasoning = doc.get("reasoning")
        if reasoning is None:
            doc["reasoning"] = {"effort": effort}
            return ["reasoning.effort"]
        if isinstance(reasoning, dict) and "effort" not in reasoning:
            reasoning["effort"] = effort
            return ["reasoning.effort"]
    return []
