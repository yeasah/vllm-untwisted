"""What gets launched: vLLM's own configuration map, an environment, and a launcher.

A configuration is the map `vllm serve --config FILE` takes -- the form configurations are
now actually written and shared in, recipes included -- plus the environment, which that
file cannot carry. It replaced an argument vector (`docs/design/configurations.md`, "The
shell scripts already specify the format"), and every reason the vector was chosen is
answered better by the map: multi-valued flags are lists, JSON-valued flags are nested maps
with no quoting, and there is one syntax for a value instead of `--k=v` beside `--k v`. It
is also simply closer to the thing being configured: the map mirrors vLLM's configuration,
where a command line is a translation of it.

**The engine is launched with the map as a file, never with flags rendered from it.**
vLLM's loader turns `false` into `--no-<key>` only when its parser defines that option,
which nothing outside vLLM's parser can know. Rendering flags here would be a second,
subtly different implementation of the same translation; passing `--config` means vLLM
reads exactly what is stored and exactly what `render()` shows.

Top-level keys are kept in vLLM's underscore spelling. vLLM accepts either, so the
choice only matters for lookup and editing here, and one spelling is what makes "set this
option" replace rather than add a second copy under the other name.
"""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

DEFAULT_LAUNCHER = ("vllm", "serve")

_ENV_HEADER = "# env: "
_LAUNCHER_HEADER = "# launcher: "


def _key(name: str) -> str:
    return name.lstrip("-").replace("-", "_")


@dataclass(frozen=True, slots=True)
class EngineConfig:
    #: Human-chosen name. In the scripts this lived in a comment above the line,
    #: which is why nothing could select it.
    name: str
    #: The map `vllm serve --config` takes, `model` included.
    options: dict[str, Any]
    #: The program the config file is handed to. A field rather than a constant because
    #: the shipped image may front it with a wrapper, and because tests need to point the
    #: whole lifecycle at something that is not vLLM.
    launcher: tuple[str, ...] = DEFAULT_LAUNCHER
    #: Environment *additions*. Some of these are load-bearing before the torch
    #: import (`PYTORCH_CUDA_ALLOC_CONF`), which is why they belong to the
    #: configuration rather than to the manager's ambient environment.
    env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        options = {_key(k): v for k, v in self.options.items()}
        model = options.pop("model", None)
        if not isinstance(model, str) or not model:
            raise ValueError(f"configuration {self.name!r} names no model")
        if "port" in options:
            # The supervisor's to assign: a stored config that pins a port cannot run twice.
            raise ValueError(f"configuration {self.name!r} pins a port; the supervisor "
                             f"assigns it")
        # Model first, as anyone writing one by hand puts it.
        object.__setattr__(self, "options", {"model": model, **options})
        object.__setattr__(self, "launcher", tuple(self.launcher))

    @property
    def model(self) -> str:
        return self.options["model"]

    def option(self, name: str) -> Any:
        """The value of an option, in either spelling, or None when absent."""
        return self.options.get(_key(name))

    def with_options(self, **options: Any) -> EngineConfig:
        """Return a copy with options set, or removed by passing None.

        The operation the fit tiers exist to perform, and the reason a configuration is a
        map: changing one setting is an assignment, not surgery on rendered text.
        """
        merged = dict(self.options)
        for name, value in options.items():
            if value is None:
                merged.pop(_key(name), None)
            else:
                merged[_key(name)] = value
        return replace(self, options=merged)

    def argv(self, port: int, config_file: str | Path) -> list[str]:
        """The process to spawn, given where `render()` was written.

        Bound to loopback, always: the router is the only thing that may reach an engine
        (`docs/design/router.md`, "Templates are the security boundary"), and vLLM's default is
        every interface. On the command line rather than in the file because vLLM ranks
        the command line above the config, so no stored configuration can undo it.
        """
        return [*self.launcher, "--config", str(config_file),
                "--host", "127.0.0.1", "--port", str(port)]

    def render(self) -> str:
        """The configuration as a person would write it: a file `vllm serve --config`
        takes as is. The environment, which that file cannot carry, rides along as header
        comments vLLM ignores and `from_yaml` reads back."""
        header = [f"{_ENV_HEADER}{k}={v}" for k, v in sorted(self.env.items())]
        if self.launcher != DEFAULT_LAUNCHER:
            header.append(_LAUNCHER_HEADER + shlex.join(self.launcher))
        # A key at a time: block style for the file, inline for a list or map value --
        # `cudagraph_capture_sizes: [1, 2, 4]`. PyYAML's "inline where only scalars"
        # style would otherwise apply to the file itself whenever every value is a scalar,
        # and to each one-key map here, so it is asked for only where a value is a
        # collection.
        body = "".join(
            yaml.safe_dump({k: v}, sort_keys=False, allow_unicode=True, width=10**6,
                           default_flow_style=None if isinstance(v, (list, dict)) else False)
            for k, v in self.options.items())
        return "".join(f"{line}\n" for line in header) + body

    @classmethod
    def from_yaml(cls, name: str, text: str) -> EngineConfig:
        """Read a vLLM config file, including one written by `render()`."""
        options = yaml.safe_load(text)
        if not isinstance(options, dict):
            raise ValueError("a vLLM config file is a mapping of option to value")
        env: dict[str, str] = {}
        launcher = DEFAULT_LAUNCHER
        for line in text.splitlines():
            if line.startswith(_ENV_HEADER):
                k, _, v = line.removeprefix(_ENV_HEADER).partition("=")
                env[k.strip()] = v
            elif line.startswith(_LAUNCHER_HEADER):
                launcher = tuple(shlex.split(line.removeprefix(_LAUNCHER_HEADER)))
        return cls(name=name, options=options, env=env, launcher=launcher)

    def to_doc(self) -> dict:
        """The stored form. Plain JSON types only, and the same shape the CLI exports."""
        return {"options": dict(self.options), "launcher": list(self.launcher),
                "env": dict(self.env)}

    @classmethod
    def from_doc(cls, name: str, doc: dict) -> EngineConfig:
        return cls(name=name, options=dict(doc["options"]), env=dict(doc.get("env", {})),
                   launcher=tuple(doc.get("launcher", DEFAULT_LAUNCHER)))


_INT = re.compile(r"-?\d+")
_NUMERIC = re.compile(r"-?\d")


def _scalar(token: str) -> Any:
    """A flag value as the map should hold it -- typed only where that is lossless.

    `--max-num-seqs 4` becomes 4 and `--gpu-memory-utilization 0.97` becomes 0.97, which
    read naturally and reach vLLM unchanged. `--revision 3.00` stays a string: as a float
    it would render as `3.0` and name a different branch. JSON objects become maps, which
    vLLM's loader turns back into JSON.
    """
    if _INT.fullmatch(token):
        return int(token)
    try:
        number = float(token)
    except ValueError:
        pass
    else:
        if repr(number) == token:
            return number
    if token.startswith(("{", "[")):
        try:
            return json.loads(token)
        except ValueError:
            pass
    return token


def options_from_args(args: list[str]) -> dict[str, Any]:
    """Convert `vllm serve` flags to the config map.

    A flag takes every following token that is not itself a flag: none is a switch
    (`true`), one a value, several a list (`--cudagraph-capture-sizes 1 2 4`). Negative
    numbers are values. `--no-x` becomes `x: false`, which vLLM's loader turns back into
    `--no-x`. Both `--k v` and `--k=v` are read.
    """
    options: dict[str, Any] = {}
    i = 0
    while i < len(args):
        arg = args[i]
        i += 1
        if not arg.startswith("-") or _NUMERIC.match(arg):
            raise ValueError(f"value {arg!r} follows no option")
        name, eq, inline = arg.partition("=")
        values = [inline] if eq else []
        while not eq and i < len(args) and (not args[i].startswith("-")
                                             or _NUMERIC.match(args[i])):
            values.append(args[i])
            i += 1
        key = _key(name)
        if not values:
            if key.startswith("no_"):
                options[key.removeprefix("no_")] = False
            else:
                options[key] = True
        elif len(values) == 1:
            options[key] = _scalar(values[0])
        else:
            options[key] = [_scalar(v) for v in values]
    return options
