"""Web search via DuckDuckGo — no API key required."""

from __future__ import annotations

from . import tool


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web. Returns result titles, snippets, and URLs. Use this for
    anything involving current events, facts you are unsure of, or the news."""
    from ddgs import DDGS

    results = list(DDGS().text(query, max_results=max_results))
    if not results:
        return "No results found."
    return "\n\n".join(
        f"{r.get('title', '')}\n{r.get('body', '')}\n{r.get('href', '')}" for r in results
    )
