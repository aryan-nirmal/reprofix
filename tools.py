from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


class ToolError(Exception):
    """Raised when a tool call violates sandbox or phase constraints."""


@dataclass(frozen=True)
class CommandResult:
    exit_code: int
    stdout: str
    stderr: str

    @property
    def passed(self) -> bool:
        return self.exit_code == 0

    def format(self, max_chars: int = 4000) -> str:
        combined = f"exit_code={self.exit_code}\nstdout:\n{self.stdout}\nstderr:\n{self.stderr}"
        if len(combined) > max_chars:
            return combined[:max_chars] + "\n... [truncated]"
        return combined


class RepoToolbox:
    """Sandboxed tools (read_file, write_file, run_command, run_tests) for a Python repo."""

    def __init__(self, repo_path: str | Path, timeout_seconds: int = 30) -> None:
        self.repo_path = Path(repo_path).resolve()
        if not self.repo_path.is_dir():
            raise ValueError(f"Repository path does not exist or is not a directory: {self.repo_path}")
        self.timeout_seconds = timeout_seconds

    def _resolve_repo_path(self, rel_path: str) -> Path:
        candidate = (self.repo_path / rel_path).resolve()
        try:
            candidate.relative_to(self.repo_path)
        except ValueError as exc:
            raise ToolError(f"Path escapes repository root: {rel_path}") from exc
        return candidate

    def _check_allowed(self, rel_norm: str, allowed_files: set[str] | None, verb: str) -> None:
        if allowed_files is None:
            return
        normalized_allowed = {
            str(self._resolve_repo_path(p).relative_to(self.repo_path))
            for p in allowed_files
        }
        if rel_norm not in normalized_allowed:
            raise ToolError(
                f"{verb} blocked: '{rel_norm}' is outside allowed files ({sorted(normalized_allowed)})"
            )

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: int = 300,
        *,
        allowed_files: set[str] | None = None,
    ) -> str:
        target = self._resolve_repo_path(path)
        rel_norm = str(target.relative_to(self.repo_path))
        self._check_allowed(rel_norm, allowed_files, "Read")
        if not target.is_file():
            raise ToolError(f"File not found: {path}")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, start_line)
        end = min(len(lines), max(start, end_line))
        numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1)]
        header = f"[{path} lines {start}-{end} of {len(lines)}]\n"
        return header + "\n".join(numbered)

    def write_file(
        self,
        path: str,
        content: str | None = None,
        *,
        old_text: str | None = None,
        new_text: str | None = None,
        allowed_files: set[str] | None = None,
    ) -> str:
        target = self._resolve_repo_path(path)
        rel_norm = str(target.relative_to(self.repo_path))
        self._check_allowed(rel_norm, allowed_files, "Write")
        if old_text is not None and new_text is not None:
            if not target.is_file():
                raise ToolError(f"File not found for patch: {path}")
            current = target.read_text(encoding="utf-8")
            count = current.count(old_text)
            if count == 0:
                raise ToolError(f"old_text not found in {rel_norm}")
            if count > 1:
                raise ToolError(f"old_text matched {count} times in {rel_norm}; provide more context")
            updated = current.replace(old_text, new_text, 1)
            target.write_text(updated, encoding="utf-8")
            return f"Patched {rel_norm} ({len(updated)} bytes)"

        if content is None:
            raise ToolError("write_file requires either 'content' or both 'old_text' and 'new_text'")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {rel_norm}"

    ALLOWED_COMMANDS = frozenset({"pytest", "ruff", "git", "python", "ls", "cat"})

    @classmethod
    def _validate_command(cls, command: str) -> None:
        stripped = command.strip()
        if not stripped:
            raise ToolError("Command must not be empty")
        try:
            tokens = shlex.split(stripped)
        except ValueError:
            tokens = stripped.split()
        idx = 0
        while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
            key, _, _ = tokens[idx].partition("=")
            if key.isidentifier():
                idx += 1
                continue
            break
        if idx >= len(tokens):
            raise ToolError("Command must include an executable")
        exe_name = Path(tokens[idx]).name.lower()
        normalized = "python" if exe_name.startswith("python") else exe_name
        if normalized not in cls.ALLOWED_COMMANDS:
            allowed = ", ".join(sorted(cls.ALLOWED_COMMANDS))
            raise ToolError(f"Command '{exe_name}' is not allowed; permitted: {allowed}")

    def run_command(self, command: str) -> CommandResult:
        self._validate_command(command)
        try:
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            repo_venv_bin = self.repo_path / ".venv" / "bin"
            if repo_venv_bin.is_dir():
                env["PATH"] = f"{repo_venv_bin}:{env.get('PATH', '')}"
            proc = subprocess.run(
                command,
                cwd=self.repo_path,
                shell=True,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
                env=env,
            )
            return CommandResult(
                exit_code=proc.returncode,
                stdout=proc.stdout.strip(),
                stderr=proc.stderr.strip(),
            )
        except subprocess.TimeoutExpired as exc:
            return CommandResult(
                exit_code=124,
                stdout=(exc.stdout or "").strip() if isinstance(exc.stdout, str) else "",
                stderr=f"Command timed out after {self.timeout_seconds}s",
            )

    def _pytest_cmd(self, target: str = "") -> str:
        venv_python = self.repo_path / ".venv" / "bin" / "python"
        py_bin = venv_python if venv_python.is_file() else Path(sys.executable)
        base = f'"{py_bin}" -m pytest -q'
        return f"{base} {target}".strip() if target.strip() else base

    def run_tests(self, target: str = "") -> CommandResult:
        if target.strip():
            for part in target.split():
                if not part.startswith("-"):
                    self._resolve_repo_path(part.split("::")[0])
        return self.run_command(self._pytest_cmd(target))

    def run_lint(self, files: list[str] | None = None) -> CommandResult:
        target = " ".join(shlex.quote(f) for f in files) if files else "."
        if shutil.which("ruff"):
            return self.run_command(f"ruff check {target}")
        ruff_in_venv = Path(sys.executable).parent / "ruff"
        if ruff_in_venv.is_file():
            return self.run_command(f'"{ruff_in_venv}" check {target}')
        # Fallback when ruff is absent outside the project venv; compileall catches syntax errors only.
        return self.run_command(f'"{sys.executable}" -m compileall -q {target}')
