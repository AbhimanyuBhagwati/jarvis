"""See through the Mac's camera: capture a frame and describe it with the
local vision model. Runs fully on-device.

Diagnostics: every run appends stage-by-stage detail to
~/.jarvis/camera.log, and the most recent frame is kept at
~/.jarvis/last-camera.jpg (overwritten each capture) so you can see
exactly what the model saw. First use triggers macOS's camera prompt.
"""

import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

from . import tool
from ..config import Config


def _log(msg: str) -> None:
    log = Path(Config.load().data_dir).expanduser() / "camera.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


@tool
def look_through_camera(question: str = "Describe what you see.") -> str:
    """Take ONE snapshot with the Mac's camera and answer a question about
    that single frame. There is no ongoing camera feed: every new question
    about the scene requires calling this again. `question` must be about
    the scene itself ("Is there a person?", "What am I holding?") — never a
    question aimed at the user. The person visible in front of the Mac is
    almost always the user themself. If the user just says "open the
    camera", use the default question."""
    import ollama

    snap = shutil.which("imagesnap") or "/opt/homebrew/bin/imagesnap"
    if not Path(snap).exists():
        _log("FAIL imagesnap binary not found")
        return "Camera capture isn't set up — run: brew install imagesnap"

    path = Path(Config.load().data_dir).expanduser() / "last-camera.jpg"
    path.unlink(missing_ok=True)
    _log(f"capture start: {snap} -w 2 -> {path} | question={question!r}")
    t0 = time.time()
    proc = subprocess.run(
        [snap, "-w", "2", str(path)], capture_output=True, text=True, timeout=30
    )
    size = path.stat().st_size if path.exists() else 0
    _log(
        f"imagesnap rc={proc.returncode} took={time.time() - t0:.1f}s "
        f"file_size={size}B stdout={proc.stdout.strip()!r} stderr={proc.stderr.strip()!r}"
    )
    if proc.returncode != 0 or size == 0:
        return (
            "Camera capture failed (see ~/.jarvis/camera.log). If no capture "
            "has ever worked, grant camera permission to the terminal in "
            "System Settings → Privacy & Security → Camera."
        )
    if size < 20_000:
        _log("WARN suspiciously small file — frame may be black/underexposed")

    t1 = time.time()
    cfg = Config.load()
    try:
        resp = ollama.Client(host=cfg.host).chat(
            model=cfg.vision_model,
            messages=[{"role": "user", "content": question, "images": [str(path)]}],
        )
    except Exception as e:
        _log(f"FAIL vision model {cfg.vision_model}: {e}")
        return f"The vision model failed: {e} (details in ~/.jarvis/camera.log)"
    answer = (resp.message.content or "").strip()
    _log(
        f"vision {cfg.vision_model} took={time.time() - t1:.1f}s "
        f"answer={answer[:160]!r}"
    )
    if not answer:
        return "The vision model returned nothing (see ~/.jarvis/camera.log)."
    return answer + " (frame kept at ~/.jarvis/last-camera.jpg if you want to check what I saw)"
