"""Config-defined specialist agents on the shared runtime.

A [agents.<name>] section in config.toml declares a specialist: its prompt
(personality + operating instructions) and its tool whitelist. Each one gets
the shared base prompt, persona, and memory — it's still Jarvis, wearing a
different hat.

Every specialist is also registered as a consult_<name> tool so the main
assistant (including voice mode) can delegate: "log this meal" routes to
the diet agent without the user switching modes.
"""

from __future__ import annotations

from typing import Any, Callable

from .agent import Agent
from .config import Config
from .llm import LLM
from .tools import REGISTRY, Tool


# Tools any agent may use even when specialists also list them.
SHARED_TOOLS = {"remember", "recall", "current_datetime", "web_search"}


def generalist_tool_names(config: Config) -> list[str] | None:
    """The main assistant's tool list: everything except tools claimed by a
    specialist. Forces delegation through consult_<name>, so specialist
    protocols (goal checks, honest ranges) actually apply."""
    claimed: set[str] = set()
    for spec in config.agents.values():
        claimed |= set(spec.get("tools", [])) - SHARED_TOOLS
    if not claimed:
        return None
    return [n for n in REGISTRY if n not in claimed]


def build_agent(
    name: str,
    config: Config,
    llm: LLM,
    on_text: Callable[[str], None],
    on_tool=None,
    confirm=None,
) -> Agent:
    spec = config.agents.get(name)
    if spec is None:
        raise KeyError(
            f"No [agents.{name}] in config.toml. Defined: {', '.join(config.agents) or 'none'}"
        )
    return Agent(
        config,
        llm,
        on_text=on_text,
        on_tool=on_tool,
        confirm=confirm,
        extra_prompt=spec.get("prompt", ""),
        tool_names=list(spec.get("tools", [])) or None,
    )


def register_consult_tools(config: Config, llm: LLM, exclude: str | None = None) -> None:
    """Expose each specialist as a consult_<name> tool for delegation."""
    for name, spec in config.agents.items():
        if name == exclude:
            continue
        _register_one(name, spec, config, llm)


def _register_one(name: str, spec: dict[str, Any], config: Config, llm: LLM) -> None:
    def consult(request: str) -> str:
        chunks: list[str] = []
        agent = build_agent(name, config, llm, on_text=chunks.append)
        agent.run_turn(request)
        reply = "".join(chunks).strip()
        return reply or f"The {name} agent had nothing to say."

    tool_name = f"consult_{name}"
    description = spec.get(
        "description",
        f"Hand a request to the {name} specialist agent and return its reply.",
    )
    REGISTRY[tool_name] = Tool(
        fn=consult,
        name=tool_name,
        description=description
        + " Pass the user's request verbatim, plus any context they gave. "
        "Relay the specialist's reply to the user faithfully — including any "
        "question the specialist asked them.",
        parameters={
            "type": "object",
            "properties": {"request": {"type": "string"}},
            "required": ["request"],
        },
        arg_types={"request": str},
        requires_confirmation=False,
    )
