"""Diet and training tools: meal logging with photo analysis, workout and
check-in tracking. Used by the diet and trainer specialist agents.

Photo analysis runs on the local vision model (config vision_model), so
food photos never leave the Mac. Calorie numbers are honest estimates —
the agents are prompted to treat them as ranges and trends, not truth.
"""

import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

from . import tool
from ..config import Config
from ..memory import get_memory


def _db():
    m = get_memory()
    m.db.executescript(
        """
        CREATE TABLE IF NOT EXISTS meals (
            id INTEGER PRIMARY KEY, ts REAL NOT NULL, description TEXT NOT NULL,
            calories INTEGER, protein INTEGER, carbs INTEGER, fat INTEGER
        );
        CREATE TABLE IF NOT EXISTS checkins (
            id INTEGER PRIMARY KEY, ts REAL NOT NULL, energy INTEGER,
            sleep_hours REAL, soreness TEXT, notes TEXT
        );
        CREATE TABLE IF NOT EXISTS workouts (
            id INTEGER PRIMARY KEY, ts REAL NOT NULL, description TEXT NOT NULL,
            completed INTEGER DEFAULT 1
        );
        """
    )
    return m.db


@tool
def analyze_food_photo(path: str) -> str:
    """Identify the foods and rough portions in a photo. Returns a breakdown
    to base calorie/macro estimates on."""
    import ollama

    cfg = Config.load()
    p = Path(path).expanduser()
    if not p.exists():
        return f"No file at {path}."
    if p.suffix.lower() in (".heic", ".heif"):
        converted = Path("/tmp") / f"jarvis-food-{int(time.time())}.jpg"
        subprocess.run(
            ["sips", "-s", "format", "jpeg", str(p), "--out", str(converted)],
            capture_output=True,
            timeout=30,
        )
        p = converted
    resp = ollama.Client(host=cfg.host).chat(
        model=cfg.vision_model,
        messages=[
            {
                "role": "user",
                "content": (
                    "List every food and drink in this photo with a rough "
                    "portion estimate for each (cups, pieces, grams). Note "
                    "anything you're unsure about. Be concise."
                ),
                "images": [str(p)],
            }
        ],
    )
    return resp.message.content or "The vision model returned nothing."


@tool
def recent_photo_messages(hours: int = 24) -> str:
    """Find photos recently sent or received in Messages (e.g. food pics the
    user texted to themselves). Returns newest file paths first."""
    import os

    root = Path("~/Library/Messages/Attachments").expanduser()
    # Probe access explicitly: rglob silently swallows PermissionError, which
    # would masquerade as "no photos" when we're actually locked out.
    try:
        os.scandir(root).close()
    except PermissionError:
        return (
            "Blocked by macOS: the terminal needs Full Disk Access to read "
            "Messages. Ask the user to enable it in System Settings → Privacy "
            "& Security → Full Disk Access, restart the terminal, and retry."
        )
    except FileNotFoundError:
        return (
            "No Messages attachments folder on this Mac — is the Messages "
            "app signed in and syncing?"
        )
    cutoff = time.time() - hours * 3600
    found: list[tuple[float, Path]] = []
    for p in root.rglob("*"):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic", ".heif"):
            mtime = p.stat().st_mtime
            if mtime > cutoff:
                found.append((mtime, p))
    if not found:
        return f"No photos in Messages from the last {hours} hours."
    found.sort(reverse=True)
    return "\n".join(str(p) for _, p in found[:10])


@tool
def log_meal(description: str, calories: int, protein: int, carbs: int, fat: int) -> str:
    """Log a meal with estimated calories and macros (grams). Estimates are
    fine — log the midpoint of your range."""
    _db().execute(
        "INSERT INTO meals (ts, description, calories, protein, carbs, fat) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (time.time(), description, calories, protein, carbs, fat),
    )
    _db().commit()
    return f"Logged: {description} (~{calories} kcal, {protein}g protein)."


@tool
def get_diet_log(days: int = 1) -> str:
    """Meals logged over the last N days, with daily calorie/protein totals."""
    since = (datetime.now() - timedelta(days=days)).timestamp()
    rows = _db().execute(
        "SELECT ts, description, calories, protein, carbs, fat FROM meals "
        "WHERE ts > ? ORDER BY ts",
        (since,),
    ).fetchall()
    if not rows:
        return f"No meals logged in the last {days} day(s)."
    lines, day_totals = [], {}
    for ts, desc, cal, pro, carb, fat in rows:
        day = datetime.fromtimestamp(ts).strftime("%a %b %d")
        lines.append(f"- {day} {datetime.fromtimestamp(ts):%I:%M %p}: {desc} "
                     f"(~{cal} kcal, {pro}p/{carb}c/{fat}f)")
        t = day_totals.setdefault(day, [0, 0])
        t[0] += cal or 0
        t[1] += pro or 0
    lines.append("Totals: " + " · ".join(
        f"{d}: ~{c} kcal, {p}g protein" for d, (c, p) in day_totals.items()
    ))
    return "\n".join(lines)


@tool
def log_checkin(energy: int, sleep_hours: float, soreness: str = "", notes: str = "") -> str:
    """Log a daily check-in: energy 1-10, hours slept, any soreness, notes."""
    _db().execute(
        "INSERT INTO checkins (ts, energy, sleep_hours, soreness, notes) VALUES (?, ?, ?, ?, ?)",
        (time.time(), energy, sleep_hours, soreness, notes),
    )
    _db().commit()
    return f"Check-in logged: energy {energy}/10, {sleep_hours}h sleep."


@tool
def log_workout(description: str, completed: bool = True) -> str:
    """Log a workout (what was done, or planned-but-skipped with completed=false)."""
    _db().execute(
        "INSERT INTO workouts (ts, description, completed) VALUES (?, ?, ?)",
        (time.time(), description, int(completed)),
    )
    _db().commit()
    return f"Workout logged: {description}."


@tool
def get_training_log(days: int = 7) -> str:
    """Workouts and check-ins from the last N days."""
    since = (datetime.now() - timedelta(days=days)).timestamp()
    db = _db()
    lines = []
    for ts, desc, done in db.execute(
        "SELECT ts, description, completed FROM workouts WHERE ts > ? ORDER BY ts", (since,)
    ):
        mark = "✓" if done else "✗ skipped"
        lines.append(f"- {datetime.fromtimestamp(ts):%a %b %d}: {desc} [{mark}]")
    for ts, energy, sleep, sore, _notes in db.execute(
        "SELECT ts, energy, sleep_hours, soreness, notes FROM checkins WHERE ts > ? ORDER BY ts",
        (since,),
    ):
        extra = f", {sore}" if sore else ""
        lines.append(
            f"- {datetime.fromtimestamp(ts):%a %b %d} check-in: energy {energy}/10, "
            f"{sleep}h sleep{extra}"
        )
    return "\n".join(lines) or f"Nothing logged in the last {days} days."
