from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, TextIO

from memory import FixMemory
from storage import StepLogger

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_CYAN = "\033[36m"
_YELLOW = "\033[33m"
_GREEN = "\033[32m"
_RED = "\033[31m"
_MAGENTA = "\033[35m"

_PHASE_STYLES = {
    "scout": (_CYAN, "reproduce bug & locate target symbols"),
    "worker": (_YELLOW, "apply minimal patch & verify locally"),
    "verifier": (_MAGENTA, "confirm tests & lint before ship"),
}


def _short(text: Any, limit: int = 84) -> str:
    single = " ".join(str(text).split())
    return single if len(single) <= limit else f"{single[: limit - 3]}..."


def _format_tool_call(call: dict[str, Any]) -> str:
    if "tool" in call:
        tool = call["tool"]
        args = call.get("args") or {}
        if tool == "read_file":
            loc = args.get("path", "")
            if args.get("start_line") or args.get("end_line"):
                loc = f"{loc}:{args.get('start_line', 1)}-{args.get('end_line', '')}"
            return f"read_file({loc})"
        if tool == "write_file":
            return f"write_file({args.get('path', '')})"
        if tool == "run_tests":
            return f"run_tests({args.get('target') or '.'})"
        if tool == "run_command":
            return f"run_command({_short(args.get('command', ''), 70)})"
        return f"{tool}({_short(args, 70)})"
    if "retry" in call:
        return f"retry({call['retry']})"
    if "error" in call:
        return f"error: {_short(call['error'], 78)}"
    return _short(call, 78)


class AgentView:
    """Claude Code / Gemini CLI-style step-by-step terminal view for Reprofix."""

    def __init__(self, stream: TextIO | None = None, *, color: bool | None = None) -> None:
        self.stream = stream or sys.stdout
        if color is None:
            is_tty = getattr(self.stream, "isatty", lambda: False)()
            self.color = bool(is_tty) and "NO_COLOR" not in os.environ
        else:
            self.color = color
        self._current_agent: str | None = None

    def _paint(self, code: str, text: str) -> str:
        return f"{code}{text}{_RESET}" if self.color else text

    def print_header(
        self,
        *,
        repo: str,
        issue: str,
        router_label: str,
        run_id: str | None = None,
        memory_enabled: bool = True,
    ) -> None:
        width = 74
        title = " reprofix "
        top = f"╭─{title}" + "─" * max(2, width - len(title) - 3) + "╮"
        bot = "╰" + "─" * (width - 2) + "╯"
        lines = [
            f"Repo:   {_short(Path(repo).name or repo, 62)} ({_short(repo, 46)})",
            f"Issue:  {_short(issue, 62)}",
            f"Router: {_short(router_label, 42)}  |  Memory: {'on' if memory_enabled else 'off'}",
        ]
        if run_id:
            lines.append(f"Run ID: {run_id}")
        self.stream.write(f"\n{self._paint(_CYAN + _BOLD, top)}\n")
        for line in lines:
            self.stream.write(f"{self._paint(_CYAN, '│')} {line}\n")
        self.stream.write(f"{self._paint(_CYAN + _BOLD, bot)}\n")
        self.stream.flush()

    def print_step(self, row: dict[str, Any]) -> None:
        agent = str(row.get("agent", "agent"))
        if agent != self._current_agent:
            self._current_agent = agent
            tone, desc = _PHASE_STYLES.get(agent, (_CYAN, agent))
            self.stream.write(f"\n{self._paint(tone + _BOLD, f'◆ {agent.upper()}')} {self._paint(_DIM, f'— {desc}')}\n")

        raw_tools = row.get("tool_calls", [])
        if isinstance(raw_tools, str):
            try:
                tool_calls = json.loads(raw_tools)
            except ValueError:
                tool_calls = []
        else:
            tool_calls = list(raw_tools or [])

        step_num = row.get("step_num", "?")
        if not tool_calls:
            self.stream.write(f"  {self._paint(_GREEN, '●')} step {step_num}: {self._paint(_BOLD, 'done')}\n")
        else:
            for call in tool_calls:
                formatted = _format_tool_call(call)
                ok = call.get("ok")
                if "error" in call or ok is False:
                    bullet = self._paint(_RED, "✗")
                elif "retry" in call:
                    bullet = self._paint(_YELLOW, "↻")
                else:
                    bullet = self._paint(_GREEN, "●")
                self.stream.write(f"  {bullet} step {step_num}: {formatted}\n")
                if call.get("error") and "tool" in call:
                    self.stream.write(f"    {self._paint(_RED, '⎿ ' + _short(call['error'], 78))}\n")

        test_result = str(row.get("test_result", "not_run"))
        parts = [
            f"model={row.get('model', '?')}",
            f"{float(row.get('latency_ms', 0.0)):.0f} ms",
            f"{int(row.get('input_tokens', 0))} in / {int(row.get('output_tokens', 0))} out",
            f"₹{float(row.get('cost_inr', 0.0)):.6f}",
        ]
        if test_result == "passed":
            parts.append(self._paint(_GREEN + _BOLD, "tests=PASSED"))
        elif test_result == "failed":
            parts.append(self._paint(_RED + _BOLD, "tests=FAILED"))
        self.stream.write(f"    {self._paint(_DIM, '⎿')} {' · '.join(parts)}\n")
        self.stream.flush()

    def print_summary(
        self,
        *,
        run_id: str,
        status: str,
        ship: bool,
        before_tests: str,
        after_tests: str,
        lint_passed: bool | None,
        edited_files: list[str],
        relevant_files: list[str],
        input_tokens: int,
        output_tokens: int,
        cost_inr: float,
        summary: str,
    ) -> None:
        tone = _GREEN if ship else (_YELLOW if status == "not_reproduced" else _RED)
        badge = "✓ SHIPPED" if ship else f"✗ {status.upper()}"
        width = 74
        top = f"╭─ {badge} ─" + "─" * max(2, width - len(badge) - 6) + "╮"
        bot = "╰" + "─" * (width - 2) + "╯"
        self.stream.write(f"\n{self._paint(tone + _BOLD, top)}\n")
        rows = [
            f"Run ID:        {run_id}",
            f"Files scouted: {', '.join(relevant_files) or '(none)'}",
            f"Files edited:  {', '.join(edited_files) or '(none)'}",
            f"Before tests:  {_short(before_tests, 58)}",
            f"After tests:   {_short(after_tests, 58)}",
            f"Lint passed:   {lint_passed if lint_passed is not None else 'n/a'}",
            f"Usage:         {input_tokens} in / {output_tokens} out (₹{cost_inr:.6f})",
            f"Summary:       {_short(summary, 58)}",
        ]
        for line in rows:
            self.stream.write(f"{self._paint(tone, '│')} {line}\n")
        self.stream.write(f"{self._paint(tone + _BOLD, bot)}\n")
        self.stream.flush()


def _parse_json_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw:
        try:
            loaded = json.loads(raw)
            return [str(x) for x in loaded] if isinstance(loaded, list) else []
        except ValueError:
            return []
    return []


def list_recorded_runs(db_path: str | Path, limit: int = 15, stream: TextIO | None = None) -> int:
    out = stream or sys.stdout
    FixMemory(db_path)
    logger = StepLogger(db_path)
    with logger._connect() as conn:
        rows = conn.execute(
            """
            SELECT run_id, status, repo, issue_text, cost_inr, created_at
            FROM fix_memory
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    if not rows:
        out.write("No recorded runs found in fix_memory.\n")
        return 1

    out.write(f"{'RUN ID':<14} {'STATUS':<16} {'REPO':<18} {'COST (INR)':<12} ISSUE\n")
    out.write("-" * 88 + "\n")
    for row in rows:
        repo_name = Path(row["repo"]).name or row["repo"]
        out.write(
            f"{row['run_id']:<14} {row['status']:<16} {_short(repo_name, 16):<18} "
            f"₹{float(row['cost_inr']):<10.6f} {_short(row['issue_text'], 40)}\n"
        )
    out.write("\nReplay any run in Claude Code view:\n  .venv/bin/python main.py --view <run_id>\n")
    return 0


def view_recorded_run(
    db_path: str | Path,
    run_id: str | None = None,
    *,
    stream: TextIO | None = None,
    color: bool | None = None,
) -> int:
    FixMemory(db_path)
    logger = StepLogger(db_path)
    target_id = run_id
    if not target_id or target_id == "__latest__":
        with logger._connect() as conn:
            mem = conn.execute("SELECT run_id FROM fix_memory ORDER BY id DESC LIMIT 1").fetchone()
        target_id = str(mem["run_id"]) if mem else logger.get_latest_run_id()

    if not target_id:
        (stream or sys.stdout).write("No recorded runs found in database.\n")
        return 1

    with logger._connect() as conn:
        mem_row = conn.execute(
            "SELECT * FROM fix_memory WHERE run_id = ? ORDER BY id DESC LIMIT 1",
            (target_id,),
        ).fetchone()
    steps = logger.get_run_rows(target_id)
    if not steps and mem_row is None:
        (stream or sys.stdout).write(f"Run '{target_id}' not found in database.\n")
        return 1

    view = AgentView(stream=stream, color=color)
    mem = dict(mem_row) if mem_row else {}
    view.print_header(
        repo=str(mem.get("repo", "(recorded run)")),
        issue=str(mem.get("issue_text", f"Replay of run {target_id}")),
        router_label="SQLite trace replay (offline)",
        run_id=target_id,
        memory_enabled=True,
    )
    for step in steps:
        view.print_step(step)

    total_in = sum(int(s.get("input_tokens", 0)) for s in steps)
    total_out = sum(int(s.get("output_tokens", 0)) for s in steps)
    total_cost = float(mem.get("cost_inr", sum(float(s.get("cost_inr", 0.0)) for s in steps)))
    status = str(mem.get("status", "unknown"))
    view.print_summary(
        run_id=target_id,
        status=status,
        ship=(status == "shipped"),
        before_tests=str(mem.get("before_tests", "n/a")),
        after_tests=str(mem.get("after_tests", "n/a")),
        lint_passed=(status == "shipped"),
        edited_files=_parse_json_list(mem.get("edited_files")),
        relevant_files=_parse_json_list(mem.get("relevant_files")),
        input_tokens=total_in,
        output_tokens=total_out,
        cost_inr=total_cost,
        summary=str(mem.get("fix_summary", "")),
    )
    return 0
