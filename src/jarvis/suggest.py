"""Weekly suggestions: movies, shows, releases, and events the user might
actually like — grounded in live web searches and the persona.

Uses a deliberately restricted tool set (web_search only) since it also runs
headless on a schedule.
"""

from __future__ import annotations

from datetime import datetime

from .config import Config
from .llm import LLM
from .memory import get_memory
from .tools import REGISTRY

SUGGEST_PROMPT = """\
You are {name}, finding weekend suggestions for {user}.

What you know about {user}:
{persona}

Today is {today}.{city_line}

Use the web_search tool (several searches: new movie releases, notable shows,
music releases, tech talks/events) to find CURRENT options. Then compose
"{user}'s weekend radar": 4-6 suggestions. For each: what it is (with a
markdown link from the search results), and one sentence on why {user}
specifically might care. Only suggest real items that appeared in search
results — never invent titles, dates, or venues. End after the list.
"""


def run_suggest(config: Config, llm: LLM, on_text) -> str:
    memory = get_memory()
    persona = memory.get_kv("persona") or "\n".join(memory.all_facts()) or "(unknown)"
    city_line = f" {config.user} is in {config.city}." if config.city else ""
    web_search = REGISTRY["web_search"]
    specs = [
        {
            "type": "function",
            "function": {
                "name": web_search.name,
                "description": web_search.description,
                "parameters": web_search.parameters,
            },
        }
    ]
    messages = [
        {
            "role": "system",
            "content": SUGGEST_PROMPT.format(
                name=config.name,
                user=config.user,
                persona=persona,
                today=datetime.now().strftime("%A, %B %d, %Y"),
                city_line=city_line,
            ),
        },
        {"role": "user", "content": "What should be on my radar this weekend?"},
    ]
    content = ""
    for _ in range(8):
        result = llm.stream_turn(messages, specs, on_text)
        assistant: dict = {"role": "assistant", "content": result.content}
        if result.tool_calls:
            assistant["tool_calls"] = result.tool_calls
        messages.append(assistant)
        if not result.tool_calls:
            content = result.content
            break
        for call in result.tool_calls:
            args = web_search.coerce_args(call["function"]["arguments"])
            try:
                out = str(web_search.fn(**args))
            except Exception as e:
                out = f"Error: {e}"
            messages.append({"role": "tool", "tool_name": "web_search", "content": out})
    if not content:
        return ""
    from .tools.notes import write_note

    title = f"Suggestions {datetime.now():%Y-%m-%d}"
    write_note(title, content)
    return title
