"""Bridge to herdr, the terminal multiplexer for coding agents.

With `herdr = true` (or FREEFALL_HERDR=1) the planner gets four lines:

    herdr agents                         every agent pane and its state
    herdr read PANE [LINES]              the last lines of one pane's terminal
    herdr wait PANE [STATE] [SECONDS]    until the pane is done, idle, blocked...
    herdr prompt PANE "text"             submit a prompt to that pane's agent

The brain runs them itself; they never reach the client's mouse or
keyboard. Each one calls the `herdr` CLI with an argument list (no shell)
and a timeout. The first three only read. `herdr prompt` sends text to an
agent that can run commands of its own, so the safety gate always asks the
user first, even with confirmations off, and its deny rules for dangerous
shell text apply to the prompt (safety/gate.py); dry-run never sends it.

What a pane prints is the output of other programs, so it goes back to the
model in its own block marked as untrusted data, with key-like tokens
scrubbed and its length capped.

Pane ids are herdr's (`w6:pG`); `herdr agents` lists them.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .redact import redact_provider_text

STATES = ("idle", "working", "blocked", "done", "unknown")
WAIT_STATES = ("idle", "working", "blocked", "done")
PANE_ID = re.compile(r"w[0-9A-Za-z]{1,8}:p[0-9A-Za-z]{1,8}")
DEFAULT_READ_LINES = 40
MAX_READ_LINES = 120
DEFAULT_WAIT_S = 30
MAX_WAIT_S = 120
MAX_AGENTS = 40
MAX_OUTPUT_CHARS = 6_000
MAX_PROMPT_CHARS = 2_000
# After a prompt, how long herdr waits to see the agent start working.
PROMPT_START_MS = 5_000
MAX_TITLE_CHARS = 80
CALL_TIMEOUT_S = 10.0
# `herdr agent wait` runs in slices this long, so a stop (Esc twice) ends a
# long wait within one slice instead of after the whole wait.
WAIT_SLICE_MS = 1_500

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


class HerdrError(Exception):
    """A herdr call that failed: not installed, no server, unknown pane, timeout."""


@dataclass
class Agent:
    pane: str
    agent: str
    status: str
    title: str = ""
    cwd: str = ""
    focused: bool = False
    tab: str = ""  # the tab's label in herdr ("HollandFood"), when it has one
    workspace: str = ""  # the workspace's label ("GeneralWork")

    def line(self) -> str:
        parts = [self.pane, self.agent or "terminal", self.status or "unknown"]
        if self.tab:
            parts.append(f"tab {json.dumps(self.tab, ensure_ascii=False)}")
        if self.workspace:
            parts.append(f"workspace {json.dumps(self.workspace, ensure_ascii=False)}")
        if self.title:
            parts.append(json.dumps(self.title, ensure_ascii=False))
        if self.cwd:
            parts.append(f"in {self.cwd}")
        if self.focused:
            parts.append("(focused)")
        return " ".join(parts)


def clean_text(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Terminal output as plain text for the model: no escape sequences or
    control characters, key-like tokens scrubbed, the end kept when long
    (the newest lines are the ones that matter)."""
    text = _ANSI.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")
    text = redact_provider_text(text)
    if len(text) > limit:
        text = "[earlier output cut]\n" + text[-limit:]
    return text


def _home_short(path: str) -> str:
    home = str(Path.home())
    if path == home:
        return "~"
    if path.startswith(home + os.sep):
        return "~" + path[len(home) :]
    return path


def _label(text: object) -> str:
    return clean_text(str(text or ""), MAX_TITLE_CHARS).replace("\n", " ")


def _agent(raw: dict, tabs: dict[str, str] | None = None, workspaces: dict[str, str] | None = None) -> Agent:
    title = _label(raw.get("terminal_title_stripped") or raw.get("terminal_title"))
    status = str(raw.get("agent_status") or "unknown")
    return Agent(
        pane=str(raw.get("pane_id") or ""),
        agent=str(raw.get("agent") or ""),
        status=status if status in STATES else "unknown",
        title=title,
        cwd=_home_short(str(raw.get("foreground_cwd") or raw.get("cwd") or "")),
        focused=bool(raw.get("focused")),
        tab=(tabs or {}).get(str(raw.get("tab_id") or ""), ""),
        workspace=(workspaces or {}).get(str(raw.get("workspace_id") or ""), ""),
    )


def _error_message(out: str, err: str) -> str:
    """herdr prints `{"error": {"code", "message"}}` on failure."""
    for text in (out, err):
        try:
            data = json.loads(text)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            e = data["error"]
            return str(e.get("message") or e.get("code") or "herdr error")
    msg = (err or out).strip().splitlines()
    return clean_text(msg[-1], 200) if msg else "herdr error"


def _error_code(out: str, err: str = "") -> str:
    """The error code herdr printed. It writes errors to stderr (stdout in
    some versions): read both."""
    for text in (out, err):
        try:
            data = json.loads(text)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            return str(data["error"].get("code") or "")
    return ""


async def run_process(argv: list[str], timeout_s: float) -> tuple[int, str, str]:
    """Run `argv` (no shell) and return (exit code, stdout, stderr). Killed
    on timeout or cancel."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(timeout_s):
            out, err = await proc.communicate()
    except (TimeoutError, asyncio.CancelledError):
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        raise
    return proc.returncode or 0, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


@dataclass
class HerdrBridge:
    """Calls the herdr CLI. `binary`: the path to herdr (found on PATH when
    empty). `runner` is replaced in tests."""

    binary: str = ""
    runner: Callable = run_process
    call_timeout_s: float = CALL_TIMEOUT_S
    _resolved: str | None = field(default=None, init=False, repr=False)

    def path(self) -> str:
        if self._resolved is None:
            found = self.binary or shutil.which("herdr") or ""
            if not found:
                raise HerdrError("herdr is not installed (no `herdr` on PATH)")
            self._resolved = found
        return self._resolved

    async def _call(self, args: list[str], timeout_s: float | None = None) -> tuple[int, str, str]:
        try:
            return await self.runner([self.path(), *args], timeout_s or self.call_timeout_s)
        except TimeoutError:
            raise HerdrError(f"herdr {args[0]} {args[1]} timed out") from None
        except OSError as exc:
            raise HerdrError(f"herdr could not start: {exc.strerror or exc}") from None

    async def _list(self, kind: str, key: str) -> list[dict]:
        code, out, err = await self._call([kind, "list"])
        if code != 0:
            raise HerdrError(_error_message(out, err))
        try:
            raw = json.loads(out)["result"][key]
        except (ValueError, KeyError, TypeError):
            raise HerdrError(f"herdr {kind} list returned something unexpected") from None
        return [r for r in raw if isinstance(r, dict)] if isinstance(raw, list) else []

    async def _labels(self, kind: str, key: str, id_key: str) -> dict[str, str]:
        """Labels by id ("w5:tA" -> "HollandFood"); {} when herdr cannot say."""
        try:
            rows = await self._list(kind, key)
        except HerdrError:
            return {}
        return {str(r.get(id_key)): _label(r.get("label")) for r in rows if r.get(id_key) and r.get("label")}

    async def agents(self) -> list[Agent]:
        """Every pane, agents and plain terminals, with its tab and workspace
        labels, so "the hollandfood panel" can be matched to a pane."""
        panes = await self._list("pane", "panes")
        tabs = await self._labels("tab", "tabs", "tab_id")
        workspaces = await self._labels("workspace", "workspaces", "workspace_id")
        return [_agent(p, tabs, workspaces) for p in panes]

    async def show(self, pane: str) -> Agent:
        """Bring `pane` into view in herdr: focus its workspace, then its tab,
        then check with herdr that the tab is the focused one (HerdrError if
        not). Changes only what herdr shows; nothing is typed into any pane."""
        check_pane(pane)
        code, out, err = await self._call(["pane", "get", pane])
        if code != 0:
            raise HerdrError(_error_message(out, err))
        try:
            info = json.loads(out)["result"]["pane"]
            tab, workspace = str(info["tab_id"]), str(info["workspace_id"])
        except (ValueError, KeyError, TypeError):
            raise HerdrError("herdr pane get returned something unexpected") from None
        for args in (["workspace", "focus", workspace], ["tab", "focus", tab]):
            code, out, err = await self._call(args)
            if code != 0:
                raise HerdrError(_error_message(out, err))
        rows = await self._list("tab", "tabs")
        if not any(str(r.get("tab_id")) == tab and r.get("focused") for r in rows):
            raise HerdrError(f"herdr did not switch to {pane}: its tab {tab} is not the focused tab")
        tabs = {str(r.get("tab_id")): _label(r.get("label")) for r in rows if r.get("tab_id") and r.get("label")}
        workspaces = await self._labels("workspace", "workspaces", "workspace_id")
        shown = _agent(info, tabs, workspaces)
        shown.focused = True
        return shown

    async def read(self, pane: str, lines: int = DEFAULT_READ_LINES) -> str:
        check_pane(pane)
        lines = max(1, min(MAX_READ_LINES, lines))
        code, out, err = await self._call(["agent", "read", pane, "--lines", str(lines), "--format", "text"])
        if code != 0:
            raise HerdrError(_error_message(out, err))
        return clean_text(out)

    async def prompt(self, pane: str, text: str) -> str:
        """Submit `text` to the agent in `pane` (`herdr agent prompt`) and
        wait until herdr sees it start working, so a `herdr wait` after it
        waits for this turn, not for the idle state before it began. Returns
        "working" (or the state herdr saw), or "sent" when the agent did not
        visibly start within PROMPT_START_MS. herdr refuses an agent that is
        blocked on a question (agent_blocked) before it sends anything. The
        caller asks the user first."""
        check_pane(pane)
        if not text.strip() or len(text) > MAX_PROMPT_CHARS or "\n" in text or text.lstrip().startswith("-"):
            raise HerdrError("prompt text must be one line, 1-2000 chars, not starting with '-'")
        code, out, err = await self._call(
            [
                "agent", "prompt", pane, text,
                "--wait", "--until", "working", "--until", "blocked", "--until", "done",
                "--timeout", str(PROMPT_START_MS),
            ],
            timeout_s=PROMPT_START_MS / 1000 + self.call_timeout_s,
        )  # fmt: skip
        if code == 0:
            try:
                status = json.loads(out)["result"]["agent"]["agent_status"]
            except (ValueError, KeyError, TypeError):
                return "sent"
            return status if status in STATES else "sent"
        error = _error_code(out, err)
        if error in ("agent_prompt_stalled", "timeout"):
            return "sent"  # submitted; herdr did not see it start working in time
        if error == "agent_blocked":
            raise HerdrError(f"the agent in {pane} is blocked on a question; it takes no new prompt until answered")
        raise HerdrError(_error_message(out, err))

    async def wait(
        self,
        pane: str,
        until: str | None = None,
        seconds: float = DEFAULT_WAIT_S,
        stopped: Callable[[], bool] = lambda: False,
    ) -> str:
        """Wait until the pane's agent reaches `until` (default: done, idle or
        blocked, herdr's own default). Returns the state reached, "timeout"
        when `seconds` pass first, or "stopped" when `stopped()` turns true."""
        check_pane(pane)
        if until is not None and until not in WAIT_STATES:
            raise HerdrError(f"unknown state {until!r}; use one of {', '.join(WAIT_STATES)}")
        deadline = time.monotonic() + max(0.0, min(MAX_WAIT_S, seconds))
        states = ["--until", until] if until else []
        while True:
            if stopped():
                return "stopped"
            left_ms = int((deadline - time.monotonic()) * 1000)
            if left_ms <= 0:
                return "timeout"
            slice_ms = max(100, min(WAIT_SLICE_MS, left_ms))
            code, out, err = await self._call(
                ["agent", "wait", pane, *states, "--timeout", str(slice_ms)],
                timeout_s=slice_ms / 1000 + self.call_timeout_s,
            )
            if code == 0:
                try:
                    status = json.loads(out)["result"]["agent"]["agent_status"]
                except (ValueError, KeyError, TypeError):
                    status = until or "unknown"
                return status if status in STATES else "unknown"
            if _error_code(out, err) != "timeout":
                raise HerdrError(_error_message(out, err))


def check_pane(pane: str) -> None:
    if not PANE_ID.fullmatch(pane):
        raise HerdrError(f"{pane!r} is not a herdr pane id (like w6:pG); herdr agents lists them")


def describe_agents(agents: list[Agent]) -> str:
    if not agents:
        return "no panes"
    shown = agents[:MAX_AGENTS]
    lines = [a.line() for a in shown]
    if len(agents) > len(shown):
        lines.append(f"... {len(agents) - len(shown)} more not listed")
    return "\n".join(lines)


def status_summary(agents: list[Agent]) -> str:
    """One short line for a spoken answer: '2 blocked (w6:p1, w7:p3), 1 working, 9 idle'."""
    agents = [a for a in agents if a.agent]  # plain terminals have no agent status
    if not agents:
        return "No agent panes are open in herdr."
    order = ("blocked", "working", "done", "idle", "unknown")
    parts = []
    for state in order:
        panes = [a.pane for a in agents if a.status == state]
        if not panes:
            continue
        if state in ("blocked", "done") and len(panes) <= 4:
            parts.append(f"{len(panes)} {state} ({', '.join(panes)})")
        else:
            parts.append(f"{len(panes)} {state}")
    return "herdr: " + ", ".join(parts) + "."
