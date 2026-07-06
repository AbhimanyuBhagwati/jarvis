"""Interactive chat REPL."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from rich.console import Console
from rich.prompt import Confirm

from .agent import Agent
from .config import Config
from .llm import LLM
from .mcp_client import mount_configured_servers
from .memory import get_memory
from .tools import REGISTRY

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(prog="jarvis", description="Local personal assistant")
    parser.add_argument(
        "action",
        nargs="?",
        choices=["agent", "digest", "reflect", "schedule", "suggest", "ui", "voice"],
        help="agent <name>: talk to a specialist agent; digest: build the morning "
        "digest now; reflect: consolidate memory and refresh the persona; suggest: "
        "movies/shows/events picks; schedule: install all recurring jobs; ui: open "
        "the web interface; voice: push-to-talk conversation",
    )
    parser.add_argument("target", nargs="?", help="specialist name for the agent action")
    parser.add_argument("-c", "--command", help="run a single message and exit")
    parser.add_argument("-m", "--model", help="override the model from config.toml")
    parser.add_argument(
        "--wake",
        action="store_true",
        help="voice mode: hands-free 'hey jarvis' activation instead of push-to-talk",
    )
    args = parser.parse_args()

    config = Config.load()
    if args.model:
        config.model = args.model

    llm = LLM(
        host=config.host,
        model=config.model,
        think=config.think,
        num_ctx=config.num_ctx,
        temperature=config.temperature,
        keep_alive=config.keep_alive,
    )
    try:
        models = llm.available_models()
    except Exception:
        console.print(
            f"[red]Can't reach Ollama at {config.host}.[/] Start it with: [bold]ollama serve[/]"
        )
        sys.exit(1)
    if config.model not in models and f"{config.model}:latest" not in models:
        console.print(
            f"[red]Model '{config.model}' is not installed.[/] "
            f"Run: [bold]ollama pull {config.model}[/]"
        )
        if models:
            console.print(f"[dim]Installed: {', '.join(models)}[/dim]")
        sys.exit(1)
    llm.sync_capabilities()

    def on_text(chunk: str) -> None:
        print(chunk, end="", flush=True)

    if args.action == "ui":
        import threading
        import webbrowser

        import uvicorn

        from .server import app as web_app, ui_token

        url = f"http://127.0.0.1:{config.ui_port}"
        console.print(f"[bold]{config.name}[/bold] web UI → [cyan]{url}[/cyan]  (Ctrl-C to stop)")
        console.print(f"[dim]access token (first login): [/dim][bold]{ui_token()}[/bold]")
        threading.Timer(1.2, webbrowser.open, args=[url]).start()
        uvicorn.run(web_app, host="127.0.0.1", port=config.ui_port, log_level="warning")
        return
    if args.action == "schedule":
        from .scheduler import install

        console.print(install(config))
        return
    if args.action == "digest":
        from .digest import run_digest

        title = run_digest(config, llm, on_text)
        if title:
            console.print(f"\n\n[dim]saved as note '{title}'[/dim]")
        else:
            console.print("[dim]no new items today[/dim]")
        return
    if args.action == "reflect":
        from .reflect import run_reflect

        console.print(run_reflect(config, llm))
        return
    if args.action == "suggest":
        from .suggest import run_suggest

        title = run_suggest(config, llm, on_text)
        console.print(
            f"\n\n[dim]saved as note '{title}'[/dim]" if title else "[dim]no suggestions[/dim]"
        )
        return

    for line in mount_configured_servers(config):
        console.print(f"[dim]{line}[/dim]")

    from .custom import generalist_tool_names, register_consult_tools

    register_consult_tools(config, llm, exclude=args.target)
    main_tools = generalist_tool_names(config)

    def on_tool(name: str, tool_args: dict[str, Any]) -> None:
        rendered = ", ".join(f"{k}={v!r}" for k, v in tool_args.items())
        console.print(f"\n[dim]⚙ {name}({rendered})[/dim]")

    def confirm(name: str, tool_args: dict[str, Any]) -> bool:
        return Confirm.ask(f"[yellow]Allow {name}?[/yellow]", default=False)

    if args.action == "voice":
        _voice_loop(config, llm, args.wake, on_tool, confirm, main_tools)
        return

    if args.action == "agent":
        from .custom import build_agent

        try:
            agent = build_agent(
                args.target or "", config, llm, on_text=on_text, on_tool=on_tool, confirm=confirm
            )
        except KeyError as e:
            console.print(f"[red]{e.args[0]}[/red]")
            sys.exit(1)
        label = args.target
    else:
        agent = Agent(
            config, llm, on_text=on_text, on_tool=on_tool, confirm=confirm,
            tool_names=main_tools,
        )
        label = config.name

    if args.command:
        agent.run_turn(args.command)
        print()
        _update_memory(llm)
        return

    console.print(
        f"[bold]{label}[/bold] ready — model [cyan]{config.model}[/cyan], "
        f"{len(agent.tool_names or REGISTRY)} tools, {get_memory().fact_count()} memories. "
        f"/tools to list them, /reset to clear, /quit to exit."
    )
    while True:
        try:
            user = console.input("\n[bold cyan]you ▸ [/bold cyan]").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not user:
            continue
        if user in ("/quit", "/exit"):
            break
        if user == "/reset":
            agent.reset()
            console.print("[dim]context cleared[/dim]")
            continue
        if user == "/tools":
            for t in REGISTRY.values():
                console.print(f"[dim]- {t.name}: {t.description.splitlines()[0]}[/dim]")
            continue
        console.print(f"[bold magenta]{label.lower()} ▸ [/bold magenta]", end="")
        try:
            agent.run_turn(user)
        except KeyboardInterrupt:
            console.print("\n[dim]interrupted[/dim]")
        print()
    _update_memory(llm)


def _voice_loop(
    config: Config, llm: LLM, wake: bool, on_tool, confirm, main_tools=None
) -> None:
    from .voice import SpeechStreamer, VoiceIO

    vio = VoiceIO(config)
    streamer: dict = {"current": None}

    def on_text(chunk: str) -> None:
        print(chunk, end="", flush=True)
        if streamer["current"] is not None:
            streamer["current"].feed(chunk)

    agent = Agent(
        config, llm, on_text=on_text, on_tool=on_tool, confirm=confirm,
        tool_names=main_tools,
    )
    console.print("[dim]warming up voice models…[/dim]", end="")
    vio.warmup()
    print("\r\x1b[2K", end="")
    import sounddevice as sd

    mic = sd.query_devices(kind="input")["name"]
    speaker = sd.query_devices(kind="output")["name"]
    console.print(f"[dim]mic: {mic} · speaking through: {speaker}[/dim]")
    if wake:
        console.print(
            f"[bold]{config.name}[/bold] listening — say [bold]\"hey jarvis\"[/bold], Ctrl-C to quit."
        )
    else:
        console.print(
            f"[bold]{config.name}[/bold] voice mode — ⏎ to talk, ⏎ again to stop, Ctrl-C to quit."
        )

    def show_partial(text: str) -> None:
        print(f"\r\x1b[2K\x1b[2m{text.strip()[-90:]}\x1b[0m", end="", flush=True)

    follow_up = False
    while True:
        try:
            if wake and follow_up:
                console.print("[dim]listening for a follow-up…[/dim]")
                heard = vio.listen(
                    stop="silence",
                    on_partial=show_partial,
                    start_timeout=config.follow_up_seconds,
                    on_speech_start=lambda: console.print("[dim]· hearing you — pause when done[/dim]"),
                )
                print("\r\x1b[2K", end="")
                if not heard:
                    follow_up = False  # window expired; require the wake word again
                    continue
            elif wake:
                console.print('\n[dim]waiting for "hey jarvis"…[/dim]')
                vio.wait_for_wake()
                console.print("[red]● listening…[/red]")
                heard = vio.listen(
                    stop="silence", on_partial=show_partial,
                    on_speech_start=lambda: console.print("[dim]· hearing you — pause when done[/dim]"),
                )
                print("\r\x1b[2K", end="")
            else:
                console.input("\n[dim]⏎ to talk[/dim]")
                console.print("[red]● recording — ⏎ to stop[/red]")
                heard = vio.listen(stop="enter", on_partial=show_partial)
                print("\r\x1b[2K", end="")
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not heard:
            console.print("[dim](heard nothing — if you were speaking, the mic may be too quiet)[/dim]")
            continue
        console.print(f"[bold cyan]you ▸ [/bold cyan]{heard}")
        console.print(f"[bold magenta]{config.name.lower()} ▸ [/bold magenta]", end="")
        streamer["current"] = SpeechStreamer(
            vio, monitor_mic=config.barge_in and wake, cancel_event=agent.cancel
        )
        barged = False
        try:
            agent.run_turn(heard)
            streamer["current"].finish()
            barged = streamer["current"].interrupted.is_set()
        except KeyboardInterrupt:
            streamer["current"].cancel()
            console.print("\n[dim]interrupted[/dim]")
        finally:
            streamer["current"] = None
        print()
        if barged:
            console.print("[dim]— you interrupted; listening[/dim]")
        from .tools.dictate import state as dictation

        if dictation["active"]:
            _dictation_loop(vio, config, dictation)
        follow_up = True
    _update_memory(llm)


def _dictation_loop(vio, config: Config, state: dict) -> None:
    """Hands-free note-taking: speech becomes note content, not commands.
    Pausing prompts 'keep writing, save, or something else?'; silence after
    that saves everything and stands down."""
    from .tools.notes import write_note

    title = state["title"]
    state["active"] = False
    stop_words = {
        "stop", "stop dictation", "save", "save it", "save the note",
        "done", "that's it", "that's all", "quit", "leave it",
    }
    lines: list[str] = []

    def show_partial(text: str) -> None:
        print(f"\r\x1b[2K\x1b[2m✎ {text.strip()[-90:]}\x1b[0m", end="", flush=True)

    console.print(
        f"[bold]✎ dictating[/bold] to '[cyan]{title}[/cyan]' — just speak; "
        "pause or say 'save' when done."
    )
    while True:
        try:
            heard = vio.listen(stop="silence", on_partial=show_partial, start_timeout=8.0)
        except (KeyboardInterrupt, EOFError):
            print()
            break
        print("\r\x1b[2K", end="")
        if heard:
            if heard.lower().strip(" .,!?") in stop_words:
                break
            lines.append(heard)
            console.print(f"[dim]✎ {heard}[/dim]")
            continue
        if not lines:
            break  # armed but never spoke; nothing to ask about
        question = "Keep writing, save, or something else?"
        console.print(f"[dim]{question}[/dim]")
        try:
            vio.speak(question)
            answer = vio.listen(stop="silence", start_timeout=6.0).lower()
        except (KeyboardInterrupt, EOFError):
            answer = ""
        if any(w in answer for w in ("keep", "continue", "more", "writing", "yes")):
            continue
        if not answer or any(
            w in answer for w in ("save", "done", "stop", "leave", "quit")
        ):
            break  # explicit save, or no response — save everything, as asked
        lines.append(answer)  # anything else was probably more content
    if lines:
        write_note(title, "\n".join(lines))
        outcome = f"Saved {len(lines)} lines to '{title}'."
        console.print(f"[dim]{outcome}[/dim]")
        try:
            vio.speak(outcome)
        except Exception:
            pass
    else:
        console.print("[dim]nothing dictated[/dim]")


def _update_memory(llm: LLM) -> None:
    """Distill the session into long-term memory before exiting."""
    try:
        console.print("[dim]updating memory…[/dim]", end="")
        learned = get_memory().extract_and_store(llm)
        print("\r\x1b[2K", end="")
    except KeyboardInterrupt:
        console.print("\r[dim]memory update skipped[/dim]")
        return
    except Exception as e:
        console.print(f"\r[dim]memory update failed: {e}[/dim]")
        return
    if learned:
        console.print(f"[dim]🧠 remembered {learned} new thing{'s' if learned > 1 else ''}[/dim]")


if __name__ == "__main__":
    main()
