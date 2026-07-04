"""Send iMessages via the Messages app.

Reliable only for recipients with an existing iMessage conversation. First
use triggers a macOS automation permission prompt. Reading messages needs
Full Disk Access to chat.db — deliberately not implemented yet.
"""

import subprocess

from . import tool


@tool(requires_confirmation=True)
def send_imessage(recipient: str, message: str) -> str:
    """Send an iMessage. recipient is a phone number (+1234567890) or the
    email/handle exactly as it appears in the Messages app."""
    r = recipient.replace('"', '\\"')
    m = message.replace('"', '\\"').replace("\\", "\\\\")
    script = f'''
        tell application "Messages"
            set svc to 1st account whose service type = iMessage
            send "{m}" to participant "{r}" of svc
        end tell'''
    proc = subprocess.run(
        ["osascript", "-e", script], capture_output=True, text=True, timeout=15
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "Messages refused the send")
    return f"iMessage sent to {recipient}."
