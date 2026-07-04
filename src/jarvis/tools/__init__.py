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
from typing import Any, Callable

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


@dataclass
class Tool:
    fn: Callable[..., Any]
    name: str
    description: str
    parameters: dict[str, Any]
    requires_confirmation: bool


REGISTRY: dict[str, Tool] = {}


def tool(fn: Callable | None = None, *, requires_confirmation: bool = False):
    def register(f: Callable) -> Callable:
        REGISTRY[f.__name__] = Tool(
            fn=f,
            name=f.__name__,
            description=inspect.getdoc(f) or f.__name__,
            parameters=_schema_for(f),
            requires_confirmation=requires_confirmation,
        )
        return f

    return register(fn) if callable(fn) else register


def _schema_for(fn: Callable) -> dict[str, Any]:
    props: dict[str, Any] = {}
    required: list[str] = []
    for param in inspect.signature(fn).parameters.values():
        props[param.name] = {"type": _JSON_TYPES.get(param.annotation, "string")}
        if param.default is inspect.Parameter.empty:
            required.append(param.name)
    return {"type": "object", "properties": props, "required": required}


def tool_specs() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in REGISTRY.values()
    ]


from . import music, system  # noqa: E402,F401  (import registers the tools)
