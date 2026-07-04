"""Thin wrapper around the local Ollama server.

All model I/O goes through this module, so swapping the inference backend
(MLX, llama.cpp, a cloud API) or adding a big-model router later only
touches this file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

import ollama

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def clean_content(text: str) -> str:
    """Remove reasoning blocks so they don't pollute the chat history.

    Some thinking models leak reasoning into content instead of the parsed
    thinking field — including a headless variant where the chat template
    swallows the opening <think> tag and only a closing tag appears.
    """
    text = _THINK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.lstrip()


class ThinkFilter:
    """Streams text through, suppressing a leading <think>...</think> block."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self, emit: Callable[[str], None]):
        self.emit = emit
        self.buf = ""
        self.state = "start"

    def feed(self, text: str) -> None:
        if self.state == "pass":
            self.emit(text)
            return
        self.buf += text
        if self.state == "start":
            lead = self.buf.lstrip()
            if lead.startswith(self.OPEN):
                self.state = "think"
            elif self.OPEN.startswith(lead[: len(self.OPEN)]):
                return  # too little text to rule out an opening tag yet
            else:
                self.state = "pass"
                self.emit(self.buf)
                self.buf = ""
                return
        if self.state == "think" and self.CLOSE in self.buf:
            after = self.buf.split(self.CLOSE, 1)[1].lstrip()
            self.state = "pass"
            self.buf = ""
            if after:
                self.emit(after)

    def flush(self) -> None:
        if self.state == "start" and self.buf:
            self.emit(self.buf)
        self.buf = ""
        self.state = "pass"


@dataclass
class TurnResult:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class LLM:
    def __init__(
        self,
        host: str,
        model: str,
        think: bool | None = None,
        num_ctx: int = 32768,
        temperature: float = 0.3,
        keep_alive: str = "-1",
    ):
        self.client = ollama.Client(host=host)
        self.model = model
        self.think = think
        self.num_ctx = num_ctx
        self.temperature = temperature
        # Bare integers (e.g. -1 = resident forever) must go as ints;
        # durations like "30m" stay strings.
        ka = str(keep_alive)
        self.keep_alive = int(ka) if ka.lstrip("-").isdigit() else keep_alive

    def available_models(self) -> list[str]:
        return [m.model for m in self.client.list().models if m.model]

    def sync_capabilities(self) -> None:
        """Drop the think param up front if the model can't reason."""
        if self.think is None:
            return
        try:
            caps = self.client.show(self.model).capabilities or []
        except ollama.ResponseError:
            return
        if "thinking" not in caps:
            self.think = None

    def stream_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text: Callable[[str], None],
        cancel=None,
    ) -> TurnResult:
        kwargs: dict[str, Any] = {}
        if self.think is not None:
            kwargs["think"] = self.think
        try:
            return self._consume(self._chat(messages, tools, kwargs), on_text, cancel)
        except ollama.ResponseError as e:
            # Non-thinking models reject the think param; drop it for good.
            if "think" in kwargs and "think" in str(e).lower():
                self.think = None
                kwargs.pop("think")
                return self._consume(self._chat(messages, tools, kwargs), on_text, cancel)
            raise

    def _chat(self, messages, tools, kwargs):
        return self.client.chat(
            model=self.model,
            messages=messages,
            tools=tools or None,
            stream=True,
            options={"num_ctx": self.num_ctx, "temperature": self.temperature},
            keep_alive=self.keep_alive,
            **kwargs,
        )

    def _consume(self, stream, on_text: Callable[[str], None], cancel=None) -> TurnResult:
        result = TurnResult()
        parts: list[str] = []
        display = ThinkFilter(on_text)
        for chunk in stream:
            if cancel is not None and cancel.is_set():
                break  # barge-in: stop consuming; caller discards the turn
            msg = chunk.message
            if msg.content:
                parts.append(msg.content)
                display.feed(msg.content)
            for tc in msg.tool_calls or []:
                result.tool_calls.append(
                    {
                        "function": {
                            "name": tc.function.name,
                            "arguments": dict(tc.function.arguments or {}),
                        }
                    }
                )
        display.flush()
        result.content = clean_content("".join(parts))
        return result
