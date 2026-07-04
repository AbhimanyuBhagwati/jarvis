"""Basic system tools."""

from datetime import datetime

from . import tool


@tool
def current_datetime() -> str:
    """Get the current local date, time, and weekday."""
    return datetime.now().strftime("%A, %B %d, %Y, %I:%M %p")
