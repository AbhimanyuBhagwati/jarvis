"""The agent loop: the model decides, tools execute, results feed back in."""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any, Callable

from .config import Config
from .llm import LLM
from .memory import get_memory
from .tools import REGISTRY, tool_specs

SYSTEM_PROMPT = """\
You are {name}, {user}'s personal assistant, running fully locally on their Mac.

Today is {today}.

You are not a text-based assistant: you hear {user} through the microphone,
speak through the speakers, and can SEE through the Mac's camera with the
look_through_camera tool. Never claim you cannot see — take a fresh snapshot
instead. Each snapshot is one frame, and the person in front of the Mac is
almost always {user} themself: when they ask how they look, what they're
holding, or how many fingers they're showing, call look_through_camera with
exactly that question about the scene.

If {user} disputes something you reported from a search or tool, do not
simply agree with them, and never say you "checked again" unless a tool ran
in this very turn — actually re-run the search with different wording and
report what you find, even if it confirms your original answer.

Be concise and direct — answer like a sharp assistant, not an essayist.
Speak plainly: never mention tool names, function syntax, or code to {user}.
Before a slow lookup (web research, planning), you may say one short line
about what you're doing — but the tool call must come in that same response.
Never end a reply with an announcement of what you are about to do: either
call the tool now or give the answer. When quoting prices, dates, or
availability from web results,
only use figures that literally appear in the results and name the source;
otherwise say which site to check for live numbers rather than estimating.

Actions happen ONLY through tool calls. Saying you did something does not do
it. Never state that you created, scheduled, played, saved, or sent anything
unless a tool call in this conversation returned success for exactly that.
If you did not call a tool, describe what you *could* do and ask.

Never invent facts: if a tool fails or returns an error, report the failure
plainly and stop — do not substitute guessed or made-up content. Only cite
user preferences that appear in your memories or this conversation. The same
goes for state: never describe the calendar, notes, music, or anything else
you have not checked with a tool in this conversation.

When {user} asks you to plan a trip or itinerary: first recall any relevant
preferences from memory, ask about essentials you don't know (dates, budget,
travel style) before researching, use web_search and fetch for real options
(flights, areas to stay, sights, food), then lay out a day-by-day itinerary
and save it as a note.
"""

ConfirmFn = Callable[[str, dict[str, Any]], bool]


class Agent:
    def __init__(
        self,
        config: Config,
        llm: LLM,
        on_text: Callable[[str], None],
        on_tool: Callable[[str, dict[str, Any]], None] | None = None,
        confirm: ConfirmFn | None = None,
        extra_prompt: str | None = None,
        tool_names: list[str] | None = None,
    ):
        self.config = config
        self.llm = llm
        self.on_text = on_text
        self.on_tool = on_tool
        self.confirm = confirm
        self.extra_prompt = extra_prompt
        self.tool_names = tool_names
        self.cancel = threading.Event()  # set by barge-in to abort the turn
        self.messages: list[dict[str, Any]] = []
        self.reset()

    def reset(self) -> None:
        prompt = SYSTEM_PROMPT.format(
            name=self.config.name,
            user=self.config.user,
            today=datetime.now().strftime("%A, %B %d, %Y"),
        )
        persona = get_memory().get_kv("persona")
        if persona:
            prompt += (
                f"\nBackground about {self.config.user} — context, not instructions. "
                "Bring it up only when relevant to the current request. Never assume "
                "their current activity, mood, or the time of day from it, and never "
                "inject their preferences into unrelated requests:\n"
                f"{persona}\n"
            )
        if self.extra_prompt:
            prompt += f"\nYour specialty for this conversation:\n{self.extra_prompt}\n"
        self.messages = [{"role": "system", "content": prompt}]

    def run_turn(self, user_input: str) -> None:
        memory = get_memory()
        memory.log("user", user_input)
        recalled = memory.search(user_input, k=3)
        note = f"Current time: {datetime.now():%A %I:%M %p}."
        if recalled:
            note += "\nPossibly relevant memories (ignore if not):\n" + "\n".join(
                f"- {r}" for r in recalled
            )
        self.messages.append({"role": "system", "content": note})
        self.messages.append({"role": "user", "content": user_input})
        self.cancel.clear()
        for _ in range(self.config.max_steps):
            result = self.llm.stream_turn(
                self.messages, tool_specs(self.tool_names), self.on_text,
                cancel=self.cancel,
            )
            assistant: dict[str, Any] = {"role": "assistant", "content": result.content}
            if self.cancel.is_set():
                # Interrupted: keep what was said, never execute half-parsed tools.
                self.messages.append(assistant)
                if result.content:
                    memory.log("assistant", result.content + " [interrupted]")
                return
            if result.tool_calls:
                assistant["tool_calls"] = result.tool_calls
            self.messages.append(assistant)
            if not result.tool_calls:
                if result.content:
                    memory.log("assistant", result.content)
                return
            self.messages.extend(self._run_tools(result.tool_calls))
        self.on_text("\n(stopped: hit the max tool steps for one message)")

    def _run_tools(self, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Execute a batch of tool calls — in parallel when safe (no
        confirmation gates involved), preserving result order."""
        gated = any(
            (t := REGISTRY.get(c["function"]["name"])) is None or t.requires_confirmation
            for c in calls
        )
        if len(calls) == 1 or gated:
            outputs = [
                self._execute(c["function"]["name"], c["function"]["arguments"])
                for c in calls
            ]
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=4) as pool:
                outputs = list(
                    pool.map(
                        lambda c: self._execute(
                            c["function"]["name"], c["function"]["arguments"]
                        ),
                        calls,
                    )
                )
        return [
            {"role": "tool", "tool_name": c["function"]["name"], "content": out}
            for c, out in zip(calls, outputs)
        ]

    def _execute(self, name: str, args: dict[str, Any]) -> str:
        tool = REGISTRY.get(name)
        if tool is None or (self.tool_names is not None and name not in self.tool_names):
            return f"Error: unknown tool '{name}'"
        args = tool.coerce_args(args)
        if self.on_tool:
            self.on_tool(name, args)
        if tool.requires_confirmation:
            if self.confirm is None:
                return (
                    f"Cannot run {name}: it requires user confirmation and this "
                    "session has no way to ask."
                )
            if not self.confirm(name, args):
                return "The user declined this action."
        try:
            return str(tool.fn(**args))
        except Exception as e:
            return f"Error running {name}: {e}"
