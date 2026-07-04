"""Explicit long-term memory tools. Passive recall happens automatically on
every turn; these are for when the user (or the model) wants memory on demand."""

from ..memory import get_memory
from . import tool


@tool
def remember(fact: str) -> str:
    """Permanently remember a fact about the user (a preference, plan, or
    detail worth knowing weeks from now). Use when the user says 'remember
    that...' or shares something clearly durable."""
    if get_memory().add_fact(fact):
        return "Remembered."
    return "Already knew that (or too similar to an existing memory)."


@tool
def recall(query: str) -> str:
    """Search long-term memory for facts about the user. Use when asked what
    you know or when past preferences would change your answer."""
    hits = get_memory().search(query, k=5, min_sim=0.3)
    if not hits:
        return "Nothing relevant in memory."
    return "\n".join(f"- {h}" for h in hits)


@tool(requires_confirmation=True)
def forget(query: str) -> str:
    """Delete the memory that best matches the query. Use when the user says
    a remembered fact is wrong or asks you to forget something."""
    removed = get_memory().forget(query)
    if removed is None:
        return "No sufficiently close memory found to forget."
    return f"Forgot: {removed}"
