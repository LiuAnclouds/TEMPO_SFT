from __future__ import annotations

from dataclasses import dataclass
import os
import queue
import sys
from typing import Any

VALID_KEYS: frozenset[str] = frozenset(
    {"1", "2", "3", "4", "v", "space", "c", "f", "x", "r", "q"}
)
TASK_KEY_TO_ID: dict[str, int] = {"1": 0, "2": 1, "3": 2, "4": 3}


@dataclass(frozen=True)
class KeyCommand:
    key: str
    episode_id: str | None = None
    source: str = "terminal"


def normalize_key_token(raw: str) -> str | None:
    if raw == " ":
        return "space"
    low = str(raw).strip().lower()
    if low == " ":
        return "space"
    return low if low in VALID_KEYS else None


def use_ansi_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR") == "1":
        return True
    return bool((sys.stderr is not None and sys.stderr.isatty()) or (sys.stdout is not None and sys.stdout.isatty()))


def style(text: str, ansi: str, *, color: bool | None = None) -> str:
    enabled = use_ansi_color() if color is None else color
    return f"\033[{ansi}m{text}\033[0m" if enabled else text


class KeyReader:
    def __init__(self, external_queue: queue.Queue[KeyCommand] | None = None) -> None:
        self._external_queue = external_queue
        self._fd: int | None = None
        self._old_attrs: Any = None

    def __enter__(self) -> "KeyReader":
        if sys.stdin is not None and sys.stdin.isatty():
            try:
                import termios
                import tty

                self._fd = sys.stdin.fileno()
                self._old_attrs = termios.tcgetattr(self._fd)
                tty.setcbreak(self._fd)
            except Exception:
                self._fd = None
                self._old_attrs = None
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._fd is not None and self._old_attrs is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except Exception:
                pass
        self._fd = None
        self._old_attrs = None

    def poll(self) -> KeyCommand | None:
        if self._external_queue is not None:
            try:
                item = self._external_queue.get_nowait()
                if isinstance(item, KeyCommand):
                    return item if item.key in VALID_KEYS else None
                key = normalize_key_token(str(item))
                if key is not None:
                    return KeyCommand(key=key, source="web")
            except queue.Empty:
                pass

        if self._fd is not None:
            try:
                import select

                ready, _, _ = select.select([self._fd], [], [], 0.0)
                if ready:
                    ch = sys.stdin.read(1)
                    key = normalize_key_token(ch)
                    if key is not None:
                        return KeyCommand(key=key, source="terminal")
            except Exception:
                pass
        return None


def format_inline_keybar(
    *,
    phase: str,
    task_id: int | None = None,
    auto_record: bool = True,
    color: bool | None = None,
) -> str:
    c = use_ansi_color() if color is None else color
    rec_tag = style("[v]Rec:ON ", "1;92", color=c) if auto_record else style("[v]Rec:OFF", "90", color=c)

    if phase in ("running", "starting"):
        task_tag = style(f"Task {task_id}" if task_id is not None else "Running", "1;92", color=c)
        return (
            f"  Keys | {task_tag} | "
            f"{style('[Space]Stop+Save', '1;96', color=c)} | "
            f"{style('[c]Success', '1;92', color=c)} | "
            f"{style('[f]Fail', '1;91', color=c)} | "
            f"{style('[x]Discard', '93', color=c)} | "
            f"{style('[q]Quit', '90', color=c)}"
        )

    if phase == "moving":
        return (
            f"  Keys | {style('Returning Home', '1;93', color=c)} | "
            f"{style('[Space]/[x]Cancel+Hold', '1;96', color=c)} | "
            f"{style('[q]Quit', '90', color=c)}"
        )

    return (
        f"  Keys | "
        f"{style('[1]Task0 [2]Task1 [3]Task2 [4]Task3', '1;92', color=c)} | "
        f"{rec_tag} | {style('[r]Home', '96', color=c)} | {style('[q]Quit', '90', color=c)}"
    )


def print_inline_keybar(**kwargs: Any) -> None:
    print(format_inline_keybar(**kwargs), flush=True)
