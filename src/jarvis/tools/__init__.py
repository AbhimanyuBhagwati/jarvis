"""Tool registry. Decorate a function with @tool and the agent can call it.

Type hints become the JSON schema; the docstring is the description the
model reads when deciding whether to call it — write docstrings for the
model, not for humans.

Tools that change things in the outside world (send, delete, post) must be
registered with requires_confirmation=True so the CLI asks before running.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


@dataclass
class Tool:
    fn: Callable[..., Any]
    name: str
    description: str
    parameters: dict[str, Any]
    arg_types: dict[str, type]
    requires_confirmation: bool

    def coerce_args(self, args: dict[str, Any]) -> dict[str, Any]:
        """Models often pass numbers and booleans as strings; fix them up."""
        out: dict[str, Any] = {}
        for key, value in args.items():
            t = self.arg_types.get(key)
            if t is bool and isinstance(value, str):
                out[key] = value.strip().lower() in ("true", "1", "yes")
            elif t in (int, float) and not isinstance(value, t):
                try:
                    out[key] = t(value)
                except (TypeError, ValueError):
                    out[key] = value
            else:
                out[key] = value
        return out


REGISTRY: dict[str, Tool] = {}


def tool(fn: Callable | None = None, *, requires_confirmation: bool = False):
    def register(f: Callable) -> Callable:
        REGISTRY[f.__name__] = Tool(
            fn=f,
            name=f.__name__,
            description=inspect.getdoc(f) or f.__name__,
            parameters=_schema_for(f),
            arg_types={
                name: hint
                for name, hint in get_type_hints(f).items()
                if name != "return" and hint in _JSON_TYPES
            },
            requires_confirmation=requires_confirmation,
        )
        return f

    return register(fn) if callable(fn) else register


def _schema_for(fn: Callable) -> dict[str, Any]:
    # get_type_hints resolves string annotations from `from __future__ import
    # annotations`; raw param.annotation would be the string "int", not int.
    hints = get_type_hints(fn)
    props: dict[str, Any] = {}
    required: list[str] = []
    for param in inspect.signature(fn).parameters.values():
        props[param.name] = {"type": _JSON_TYPES.get(hints.get(param.name), "string")}
        if param.default is inspect.Parameter.empty:
            required.append(param.name)
    return {"type": "object", "properties": props, "required": required}


def tool_specs(names: list[str] | None = None) -> list[dict[str, Any]]:
    """Specs for the model. names restricts to a whitelist (custom agents)."""
    selected = (
        [REGISTRY[n] for n in names if n in REGISTRY]
        if names is not None
        else list(REGISTRY.values())
    )
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in selected
    ]


from ..config import Config as _Config  # noqa: E402

if _Config.load().music == "apple":
    from . import music  # noqa: F401
else:
    from . import music_yt  # noqa: F401
from . import calendar, camera, dictate, health, mac, messages, notes, remember, system, web  # noqa: E402,F401  (import registers the tools)
