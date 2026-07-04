"""Nightly reflection: consolidate memory and refresh the persona briefing.

This is the self-evolution loop. Consolidation merges facts that drifted in
as near-duplicates and resolves contradictions; the persona pass distills
everything into a short briefing that agent.py bakes into the system prompt
of every future session. Old facts are archived, never destroyed, and a
size-change guard aborts consolidation if the model tries to rewrite
history too aggressively.
"""

from __future__ import annotations

from .config import Config
from .llm import LLM
from .memory import _parse_facts, get_memory

CONSOLIDATE_PROMPT = """\
You maintain the long-term memory of a personal assistant. Below are the
stored facts about the user, one per line, oldest first.

Rewrite them as a cleaned list:
- Merge facts that say the same thing into one clear statement.
- If two facts contradict, keep only the later (more recent) one.
- Keep every distinct piece of information. Do NOT invent anything new and
  do NOT drop unique facts.
- Keep each fact short and standalone.

Respond with ONLY a JSON array of strings.
"""

PERSONA_PROMPT = """\
From the facts below, write a briefing about {user} for a personal assistant:
3-5 plain sentences covering who they are, what they are working on, and
their known preferences. Describe — do not prescribe: state facts about
{user}, never instructions for the assistant, no "the assistant should",
no advice. Use only the given facts, no speculation. Respond with only the
briefing text.
"""


def run_reflect(config: Config, llm: LLM) -> str:
    memory = get_memory()
    report: list[str] = []

    facts = memory.all_facts()
    if len(facts) >= 3:
        listing = "\n".join(facts)
        raw = llm.stream_turn(
            [
                {"role": "system", "content": CONSOLIDATE_PROMPT},
                {"role": "user", "content": listing},
            ],
            [],
            lambda _: None,
        ).content
        cleaned = _parse_facts(raw)
        if not cleaned:
            report.append("consolidation skipped (unparseable model output)")
        elif len(facts) >= 6 and not 0.5 <= len(cleaned) / len(facts) <= 1.2:
            report.append(
                f"consolidation skipped (suspicious rewrite: {len(facts)} → {len(cleaned)} facts)"
            )
        else:
            memory.replace_facts(cleaned)
            report.append(f"facts consolidated: {len(facts)} → {memory.fact_count()}")

    current = memory.all_facts()
    if current:
        persona = llm.stream_turn(
            [
                {
                    "role": "system",
                    "content": PERSONA_PROMPT.format(user=config.user),
                },
                {"role": "user", "content": "\n".join(current)},
            ],
            [],
            lambda _: None,
        ).content.strip()
        if persona:
            memory.set_kv("persona", persona)
            report.append(f"persona updated:\n{persona}")

    return "\n".join(report) or "nothing to reflect on yet"
