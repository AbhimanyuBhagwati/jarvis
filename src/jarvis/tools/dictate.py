"""Hands-free dictation: a voice-mode state the model switches on.

The tool only arms the mode; the voice loop in cli.py does the actual
capture — everything the user says becomes note content (not commands)
until they pause or say stop/save/quit.
"""

from datetime import datetime

from . import tool

state = {"active": False, "title": ""}


@tool
def start_dictation(title: str = "") -> str:
    """Switch voice mode into hands-free note dictation: everything the user
    says next is written into a note verbatim — not treated as commands —
    until they pause or say stop/save/quit. Use this the moment the user
    says they want to write, dictate, or take down a note. Pass a short
    title if their request implies one."""
    state["active"] = True
    state["title"] = title.strip() or f"Dictation {datetime.now():%b %d %H.%M}"
    return (
        f"Dictation mode armed for note '{state['title']}'. Reply with ONE "
        "short line telling the user to start speaking — their words will "
        "be written down until they pause or say stop."
    )
