"""See through the Mac's camera: capture a frame and describe it with the
local vision model. Photo never leaves the machine and is deleted after
analysis. First use triggers macOS's camera permission prompt.
"""

import shutil
import subprocess
import time
from pathlib import Path

from . import tool
from ..config import Config


@tool
def look_through_camera(question: str = "Describe what you see.") -> str:
    """Take ONE snapshot with the Mac's camera and answer a question about
    that single frame. There is no ongoing camera feed: every new question
    about the scene requires calling this again. `question` must be about
    the scene itself ("Is there a person?", "What am I holding?") — never a
    question aimed at the user. If the user just says "open the camera",
    use the default question."""
    import ollama

    snap = shutil.which("imagesnap") or "/opt/homebrew/bin/imagesnap"
    if not Path(snap).exists():
        return "Camera capture isn't set up — run: brew install imagesnap"
    path = Path(f"/tmp/jarvis-cam-{int(time.time())}.jpg")
    proc = subprocess.run(
        [snap, "-w", "1.5", str(path)], capture_output=True, text=True, timeout=20
    )
    if proc.returncode != 0 or not path.exists():
        return (
            "Couldn't capture from the camera — macOS may need you to grant "
            "camera permission to the terminal (a prompt should have appeared)."
        )
    try:
        cfg = Config.load()
        resp = ollama.Client(host=cfg.host).chat(
            model=cfg.vision_model,
            messages=[{"role": "user", "content": question, "images": [str(path)]}],
        )
        return resp.message.content or "The vision model returned nothing."
    finally:
        path.unlink(missing_ok=True)
