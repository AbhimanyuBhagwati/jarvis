"""Install the launchd job that delivers the morning digest.

launchd (not cron) is the right macOS primitive: calendar jobs missed while
the laptop sleeps run on wake instead of being skipped.
"""

from __future__ import annotations

import plistlib
import shutil
import subprocess
from pathlib import Path

from .config import Config

LABEL = "com.jarvis.digest"
PLIST = Path(f"~/Library/LaunchAgents/{LABEL}.plist").expanduser()


def install(config: Config) -> str:
    uv = shutil.which("uv") or str(Path("~/.local/bin/uv").expanduser())
    project = Path(__file__).resolve().parents[2]
    log = Path(config.data_dir).expanduser() / "digest.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    spec = {
        "Label": LABEL,
        "ProgramArguments": [uv, "run", "--project", str(project), "jarvis", "digest"],
        "StartCalendarInterval": {"Hour": config.digest_hour, "Minute": 0},
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
    }
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(plistlib.dumps(spec))
    subprocess.run(["launchctl", "unload", str(PLIST)], capture_output=True)
    result = subprocess.run(
        ["launchctl", "load", str(PLIST)], capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"launchctl load failed: {result.stderr.strip()}")
    return (
        f"Daily digest scheduled for {config.digest_hour:02d}:00 "
        f"({PLIST}). Output logs to {log}. "
        f"Remove with: launchctl unload {PLIST} && rm {PLIST}"
    )
