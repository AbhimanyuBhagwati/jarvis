"""Read and create macOS Calendar events via EventKit.

First use triggers a one-time macOS calendar-access prompt. EventKit imports
happen inside functions so the rest of the assistant works even if access
is denied.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta

from . import tool

_FULL_ACCESS = 3


def _store():
    from EventKit import EKEntityTypeEvent, EKEventStore

    store = EKEventStore.alloc().init()
    if EKEventStore.authorizationStatusForEntityType_(EKEntityTypeEvent) == _FULL_ACCESS:
        return store
    granted = {}
    done = threading.Event()

    def cb(ok, _err):
        granted["ok"] = bool(ok)
        done.set()

    store.requestFullAccessToEventsWithCompletion_(cb)
    if not done.wait(timeout=30) or not granted.get("ok"):
        raise RuntimeError(
            "Calendar access not granted. Enable it in System Settings → "
            "Privacy & Security → Calendars, then try again."
        )
    return store


def _nsdate(dt: datetime):
    from Foundation import NSDate

    return NSDate.dateWithTimeIntervalSince1970_(dt.timestamp())


@tool
def list_calendar_events(days: int = 1) -> str:
    """List the user's calendar events from now through the next N days
    (1 = rest of today and tomorrow)."""
    store = _store()
    now = datetime.now()
    end = (now + timedelta(days=days)).replace(hour=23, minute=59)
    pred = store.predicateForEventsWithStartDate_endDate_calendars_(
        _nsdate(now), _nsdate(end), None
    )
    events = store.eventsMatchingPredicate_(pred) or []
    if not events:
        return f"No events between now and {end.strftime('%A %b %d')}."
    lines = []
    for ev in sorted(events, key=lambda e: e.startDate().timeIntervalSince1970()):
        start = datetime.fromtimestamp(ev.startDate().timeIntervalSince1970())
        stop = datetime.fromtimestamp(ev.endDate().timeIntervalSince1970())
        lines.append(
            f"- {start.strftime('%a %b %d %I:%M %p')}–{stop.strftime('%I:%M %p')}: "
            f"{ev.title()} ({ev.calendar().title()})"
        )
    return "\n".join(lines)


@tool(requires_confirmation=True)
def create_calendar_event(title: str, start_iso: str, duration_minutes: int = 60) -> str:
    """Create an event on the user's default calendar. start_iso is local time
    in ISO format, e.g. 2026-07-05T14:00."""
    from EventKit import EKEvent, EKSpanThisEvent

    start = datetime.fromisoformat(start_iso)
    end = start + timedelta(minutes=duration_minutes)
    store = _store()
    event = EKEvent.eventWithEventStore_(store)
    event.setTitle_(title)
    event.setStartDate_(_nsdate(start))
    event.setEndDate_(_nsdate(end))
    event.setCalendar_(store.defaultCalendarForNewEvents())
    ok, err = store.saveEvent_span_error_(event, EKSpanThisEvent, None)
    if not ok:
        raise RuntimeError(f"Could not save event: {err}")
    return f"Created '{title}' on {start.strftime('%A %b %d at %I:%M %p')} ({duration_minutes} min)."
