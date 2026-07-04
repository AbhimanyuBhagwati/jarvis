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
        choices=["digest", "reflect", "schedule", "voice"],
        help="digest: build the morning digest now; reflect: consolidate memory and "
        "refresh the persona; schedule: install the daily digest + reflection jobs; "
        "voice: push-to-talk conversation",
    )
    parser.add_argument("-c", "--command", help="run a single message and exit")
    parser.add_argument("-m", "--model", help="override the model from config.toml")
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

    for line in mount_configured_servers(config):
        console.print(f"[dim]{line}[/dim]")

    def on_tool(name: str, tool_args: dict[str, Any]) -> None:
        rendered = ", ".join(f"{k}={v!r}" for k, v in tool_args.items())
        console.print(f"\n[dim]⚙ {name}({rendered})[/dim]")

    def confirm(name: str, tool_args: dict[str, Any]) -> bool:
        return Confirm.ask(f"[yellow]Allow {name}?[/yellow]", default=False)

    agent = Agent(config, llm, on_text=on_text, on_tool=on_tool, confirm=confirm)

    if args.action == "voice":
        _voice_loop(agent, config, llm)
        return

    if args.command:
        agent.run_turn(args.command)
        print()
        _update_memory(llm)
        return

    console.print(
        f"[bold]{config.name}[/bold] ready — model [cyan]{config.model}[/cyan], "
        f"{len(REGISTRY)} tools, {get_memory().fact_count()} memories. "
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
        console.print(f"[bold magenta]{config.name.lower()} ▸ [/bold magenta]", end="")
        try:
            agent.run_turn(user)
        except KeyboardInterrupt:
            console.print("\n[dim]interrupted[/dim]")
        print()
    _update_memory(llm)


def _voice_loop(agent: Agent, config: Config, llm: LLM) -> None:
    from .voice import VoiceIO

    vio = VoiceIO(config)
    console.print(
        f"[bold]{config.name}[/bold] voice mode — ⏎ to talk, ⏎ again to stop, Ctrl-C to quit."
    )
    while True:
        try:
            console.input("\n[dim]⏎ to talk[/dim]")
            console.print("[red]● recording — ⏎ to stop[/red]")
            heard = vio.listen()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not heard:
            console.print("[dim](heard nothing)[/dim]")
            continue
        console.print(f"[bold cyan]you ▸ [/bold cyan]{heard}")
        console.print(f"[bold magenta]{config.name.lower()} ▸ [/bold magenta]", end="")
        start = len(agent.messages)
        try:
            agent.run_turn(heard)
        except KeyboardInterrupt:
            console.print("\n[dim]interrupted[/dim]")
        print()
        # Speak only what the assistant actually said this turn.
        reply = " ".join(
            m["content"]
            for m in agent.messages[start:]
            if m["role"] == "assistant" and m.get("content")
        )
        try:
            vio.speak(reply)
        except Exception as e:
            console.print(f"[dim]tts failed: {e}[/dim]")
    _update_memory(llm)


def _update_memory(llm: LLM) -> None:
    """Distill the session into long-term memory before exiting."""
    try:
        learned = get_memory().extract_and_store(llm)
    except Exception as e:
        console.print(f"[dim]memory update failed: {e}[/dim]")
        return
    if learned:
        console.print(f"[dim]🧠 remembered {learned} new thing{'s' if learned > 1 else ''}[/dim]")


if __name__ == "__main__":
    main()
