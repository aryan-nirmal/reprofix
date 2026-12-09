from __future__ import annotations

import json
import re
import shlex
import shutil
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from memory import FixMemory, format_recall
from storage import StepLogger
from tools import RepoToolbox, ToolError

DEFAULT_ROUTER_URL = "http://localhost:8000/v1/chat"


class RouterError(Exception):
    """Raised when calling llm-router fails."""


@dataclass(frozen=True)
class RouterReply:
    response: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_inr: float
    retried: bool = False


class LLMRouter(Protocol):
    def chat(self, prompt: str) -> RouterReply: ...


class RouterClient:
    """HTTP client for the local llm-router POST /v1/chat endpoint."""

    def __init__(self, router_url: str = DEFAULT_ROUTER_URL, timeout: float = 150.0) -> None:
        self.router_url = router_url
        self.timeout = timeout

    def chat(self, prompt: str) -> RouterReply:
        retried = False
        for attempt in range(2):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(self.router_url, json={"prompt": prompt})
            except httpx.HTTPError as exc:
                raise RouterError(f"Failed to reach llm-router at {self.router_url}: {exc}") from exc

            if resp.status_code == 502 and "empty or null content" in resp.text and attempt == 0:
                retried = True
                continue

            if resp.status_code >= 400:
                raise RouterError(f"llm-router returned HTTP {resp.status_code}: {resp.text[:300]}")

            try:
                data = resp.json()
                text = data.get("response")
                if (not isinstance(text, str) or not text.strip()) and attempt == 0:
                    retried = True
                    continue
                if not isinstance(text, str) or not text.strip():
                    raise RouterError("llm-router returned empty or null content after retry")
                return RouterReply(
                    response=text,
                    model=str(data["model"]),
                    input_tokens=int(data["input_tokens"]),
                    output_tokens=int(data["output_tokens"]),
                    latency_ms=float(data["latency_ms"]),
                    cost_inr=float(data["cost_inr"]),
                    retried=retried,
                )
            except RouterError:
                raise
            except (KeyError, TypeError, ValueError) as exc:
                raise RouterError(f"Malformed response from llm-router: {exc}") from exc

        raise RouterError("llm-router returned empty or null content after retry")


@dataclass
class PipelineResult:
    run_id: str
    status: str  # "shipped" | "not_reproduced" | "verification_failed" | "error"
    ship: bool
    message: str
    reproduced: bool = False
    relevant_files: list[str] = field(default_factory=list)
    edited_files: list[str] = field(default_factory=list)
    before_tests: str = "not_run"
    after_tests: str = "not_run"
    lint_passed: bool = False
    total_cost_inr: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0


def _extract_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    pos = 0
    while (idx := stripped.find("{", pos)) != -1:
        try:
            obj, end = decoder.raw_decode(stripped, idx=idx)
            if isinstance(obj, dict):
                candidates.append(obj)
            pos = end
        except json.JSONDecodeError:
            pos = idx + 1

    if not candidates:
        raise ValueError("No valid JSON object found in response")

    for obj in candidates:
        if "action" in obj:
            return obj
    for obj in candidates:
        if any(k in obj for k in ("tool", "result", "reproduced", "edited_files", "ship")):
            return obj
    return candidates[0]


def _dispatch_tool(
    toolbox: RepoToolbox,
    tool_name: str,
    args: dict[str, Any],
    *,
    allowed_tools: set[str],
    allowed_write_files: set[str] | None,
    allowed_read_files: set[str] | None = None,
    lint_files: list[str] | None = None,
) -> tuple[str, str | None, bool | None]:
    """Execute one tool call. Returns (output_text, test_result_or_none, lint_passed_or_none)."""
    if tool_name not in allowed_tools:
        raise ToolError(f"Tool '{tool_name}' is not allowed in this agent phase")

    if tool_name == "read_file":
        out = toolbox.read_file(
            path=str(args["path"]),
            start_line=int(args.get("start_line", 1)),
            end_line=int(args.get("end_line", 300)),
            allowed_files=allowed_read_files,
        )
        return out, None, None

    if tool_name == "write_file":
        out = toolbox.write_file(
            path=str(args["path"]),
            content=args.get("content") if "content" in args else None,
            old_text=args.get("old_text") if "old_text" in args else None,
            new_text=args.get("new_text") if "new_text" in args else None,
            allowed_files=allowed_write_files,
        )
        return out, None, None

    if tool_name == "run_command":
        cmd = str(args["command"])
        if lint_files and "ruff" in cmd and cmd.strip().endswith("check ."):
            quoted = " ".join(shlex.quote(f) for f in lint_files)
            cmd = cmd.strip()[:-1] + quoted
        res = toolbox.run_command(cmd)
        lint_ok: bool | None = None
        if any(tok in cmd for tok in ("ruff", "flake8", "pylint", "compileall", "py_compile")):
            lint_ok = res.passed
        return res.format(), None, lint_ok

    if tool_name == "run_tests":
        res = toolbox.run_tests(target=str(args.get("target", "")))
        return res.format(), ("passed" if res.passed else "failed"), None

    raise ToolError(f"Unknown tool: {tool_name}")


def _build_step_prompt(
    *,
    agent: str,
    instructions: str,
    history: list[str],
) -> str:
    hist_block = "\n".join(history[-5:]) if history else "(none yet)"
    return (
        f"You are the {agent.upper()} agent inside Reprofix.\n"
        f"{instructions}\n\n"
        "Available tools (pick ONE tool per turn, or return action='done'):\n"
        '- read_file: {"action":"tool","tool":"read_file","args":{"path":"rel/path.py","start_line":1,"end_line":300}}\n'
        '- write_file: {"action":"tool","tool":"write_file","args":{"path":"rel/path.py","old_text":"<exact lines>","new_text":"<replacement lines>"}} (or {"path":...,"content":"<full file>"})\n'
        '- run_command: {"action":"tool","tool":"run_command","args":{"command":"<shell command>"}}\n'
        '- run_tests: {"action":"tool","tool":"run_tests","args":{"target":"optional/test_path.py"}}\n\n'
        "Respond with ONLY one valid JSON object and nothing else.\n\n"
        f"Recent steps:\n{hist_block}"
    )


def _run_agent_loop(
    *,
    run_id: str,
    agent: str,
    instructions: str,
    router: LLMRouter,
    toolbox: RepoToolbox,
    logger: StepLogger,
    allowed_tools: set[str],
    allowed_write_files: set[str] | None = None,
    allowed_read_files: set[str] | None = None,
    lint_files: list[str] | None = None,
    require_tests_first: bool = False,
    require_worker_tests: bool = True,
    max_failed_attempts: int = 2,
    max_steps: int = 10,
) -> tuple[dict[str, Any], dict[str, Any]]:
    history: list[str] = []
    last_test_result = "not_run"
    last_lint_passed: bool | None = None
    edited_files: list[str] = []
    scout_ran_tests = False
    scout_ran_repro_cmd = False
    worker_wrote_file = False
    worker_tested_after_write = False
    worker_failed_test_attempts = 0
    worker_post_pass_retried = False
    totals = {"cost_inr": 0.0, "input_tokens": 0, "output_tokens": 0}

    for step_num in range(1, max_steps + 1):
        prompt = _build_step_prompt(agent=agent, instructions=instructions, history=history)
        try:
            reply = router.chat(prompt)
        except RouterError as exc:
            if "after retry" in str(exc) or "empty or null content" in str(exc):
                logger.log_step(
                    run_id=run_id,
                    step_num=step_num,
                    agent=agent,
                    prompt=prompt,
                    model="router_error",
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=0.0,
                    cost_inr=0.0,
                    tool_calls=[{"retry": "empty_or_null_content", "error": str(exc)}],
                    test_result=last_test_result,
                )
            raise

        totals["cost_inr"] += reply.cost_inr
        totals["input_tokens"] += reply.input_tokens
        totals["output_tokens"] += reply.output_tokens

        step_tools: list[dict[str, Any]] = []
        if getattr(reply, "retried", False):
            step_tools.append({"retry": "empty_or_null_content", "attempt": 2, "model": reply.model})
        step_test_result = "not_run"

        try:
            action_obj = _extract_json(reply.response)
            action = action_obj.get("action")
            if action is None:
                if "tool" in action_obj:
                    action = "tool"
                elif "result" in action_obj:
                    action = "done"
                elif any(k in action_obj for k in ("reproduced", "edited_files", "ship")):
                    action = "done"
                    action_obj = {"action": "done", "result": action_obj}

            if action == "done":
                result = action_obj.get("result")
                if not isinstance(result, dict):
                    raise ValueError("'done' response must include a 'result' object")

                if (
                    agent == "scout"
                    and require_tests_first
                    and scout_ran_tests
                    and last_test_result == "passed"
                    and not scout_ran_repro_cmd
                ):
                    history.append(
                        f"Step {step_num}: Rejected 'done' because run_tests passed; "
                        "run one reproduction command via run_command first."
                    )
                    step_tools.append({"error": "reproduction command required after passing run_tests"})
                    logger.log_step(
                        run_id=run_id,
                        step_num=step_num,
                        agent=agent,
                        prompt=prompt,
                        model=reply.model,
                        input_tokens=reply.input_tokens,
                        output_tokens=reply.output_tokens,
                        latency_ms=reply.latency_ms,
                        cost_inr=reply.cost_inr,
                        tool_calls=step_tools,
                        test_result=last_test_result,
                    )
                    continue

                if agent == "worker" and require_worker_tests:
                    if worker_wrote_file and not worker_tested_after_write:
                        history.append(
                            f"Step {step_num}: Rejected 'done' because Worker must run run_tests "
                            "on affected_tests and inspect output after editing."
                        )
                        step_tools.append({"error": "worker must run_tests after write_file"})
                        logger.log_step(
                            run_id=run_id,
                            step_num=step_num,
                            agent=agent,
                            prompt=prompt,
                            model=reply.model,
                            input_tokens=reply.input_tokens,
                            output_tokens=reply.output_tokens,
                            latency_ms=reply.latency_ms,
                            cost_inr=reply.cost_inr,
                            tool_calls=step_tools,
                            test_result=last_test_result,
                        )
                        continue
                    if worker_tested_after_write and last_test_result == "failed":
                        if worker_failed_test_attempts >= max_failed_attempts:
                            result.setdefault("tests_still_failing", True)
                        else:
                            history.append(
                                f"Step {step_num}: Rejected 'done' because run_tests failed "
                                f"(attempt {worker_failed_test_attempts}/{max_failed_attempts}); read the failing test "
                                "output above and edit again before finishing."
                            )
                            step_tools.append({"error": "worker tests failed; edit again"})
                            logger.log_step(
                                run_id=run_id,
                                step_num=step_num,
                                agent=agent,
                                prompt=prompt,
                                model=reply.model,
                                input_tokens=reply.input_tokens,
                                output_tokens=reply.output_tokens,
                                latency_ms=reply.latency_ms,
                                cost_inr=reply.cost_inr,
                                tool_calls=step_tools,
                                test_result=last_test_result,
                            )
                            continue

                if agent == "worker" and require_worker_tests and edited_files and last_test_result == "passed":
                    lint_res = toolbox.run_lint(edited_files)
                    if not lint_res.passed:
                        quoted_ed = " ".join(shlex.quote(f) for f in edited_files)
                        if (toolbox.repo_path / ".venv" / "bin" / "ruff").is_file() or shutil.which("ruff"):
                            toolbox.run_command(f"ruff check --fix {quoted_ed}")
                            lint_res = toolbox.run_lint(edited_files)
                    if not lint_res.passed:
                        history.append(
                            f"Step {step_num}: Rejected 'done' because ruff check failed on edited files; "
                            f"wrap long lines under limit and fix lint errors:\n{lint_res.format()}"
                        )
                        step_tools.append({"error": "worker lint failed; fix edited files"})
                        logger.log_step(
                            run_id=run_id,
                            step_num=step_num,
                            agent=agent,
                            prompt=prompt,
                            model=reply.model,
                            input_tokens=reply.input_tokens,
                            output_tokens=reply.output_tokens,
                            latency_ms=reply.latency_ms,
                            cost_inr=reply.cost_inr,
                            tool_calls=step_tools,
                            test_result=last_test_result,
                        )
                        continue

                if agent == "verifier" and (last_test_result == "not_run" or last_lint_passed is None):
                    # Enforce factual verification via tool execution before finishing.
                    history.append(
                        f"Step {step_num}: Rejected 'done' because run_tests "
                        f"(currently: {last_test_result}) and lint via run_command "
                        f"(currently: {'not_run' if last_lint_passed is None else last_lint_passed}) must run first."
                    )
                    step_tools.append({"error": "verification incomplete"})
                    logger.log_step(
                        run_id=run_id,
                        step_num=step_num,
                        agent=agent,
                        prompt=prompt,
                        model=reply.model,
                        input_tokens=reply.input_tokens,
                        output_tokens=reply.output_tokens,
                        latency_ms=reply.latency_ms,
                        cost_inr=reply.cost_inr,
                        tool_calls=step_tools,
                        test_result=last_test_result,
                    )
                    continue

                logger.log_step(
                    run_id=run_id,
                    step_num=step_num,
                    agent=agent,
                    prompt=prompt,
                    model=reply.model,
                    input_tokens=reply.input_tokens,
                    output_tokens=reply.output_tokens,
                    latency_ms=reply.latency_ms,
                    cost_inr=reply.cost_inr,
                    tool_calls=step_tools,
                    test_result=last_test_result,
                )
                return result, {
                    **totals,
                    "last_test_result": last_test_result,
                    "last_lint_passed": bool(last_lint_passed),
                    "edited_files": edited_files,
                }

            if action != "tool":
                raise ValueError(f"Invalid action '{action}'; expected 'tool' or 'done'")

            if agent == "worker" and worker_wrote_file and last_test_result == "passed":
                if not worker_post_pass_retried:
                    worker_post_pass_retried = True
                    raise ToolError(
                        "run_tests already passed; do NOT run extra reads/commands — return action='done' now"
                    )
                quoted_ed = " ".join(shlex.quote(f) for f in edited_files)
                if (toolbox.repo_path / ".venv" / "bin" / "ruff").is_file() or shutil.which("ruff"):
                    toolbox.run_command(f"ruff check --fix {quoted_ed}")
                lint_res = toolbox.run_lint(edited_files)
                if lint_res.passed:
                    step_tools.append({"auto_done": "tests_and_lint_passed"})
                    logger.log_step(
                        run_id=run_id,
                        step_num=step_num,
                        agent=agent,
                        prompt=prompt,
                        model=reply.model,
                        input_tokens=reply.input_tokens,
                        output_tokens=reply.output_tokens,
                        latency_ms=reply.latency_ms,
                        cost_inr=reply.cost_inr,
                        tool_calls=step_tools,
                        test_result=last_test_result,
                    )
                    return {
                        "edited_files": sorted(set(edited_files)),
                        "fix_summary": "Applied fix; affected tests and ruff check passed.",
                    }, {
                        **totals,
                        "last_test_result": last_test_result,
                        "last_lint_passed": True,
                        "edited_files": edited_files,
                    }
                raise ToolError(f"ruff check failed on edited files:\n{lint_res.format()}")

            tool_name = str(action_obj["tool"])
            args = action_obj.get("args") or {}
            if not isinstance(args, dict):
                raise TypeError("'args' must be an object")

            if agent == "scout" and require_tests_first and not scout_ran_tests and tool_name != "run_tests":
                raise ToolError("Scout must run run_tests on affected_tests first before other tools")
            if agent == "worker" and worker_failed_test_attempts >= max_failed_attempts and tool_name == "write_file":
                raise ToolError(
                    f"Max {max_failed_attempts} failed test attempts reached; return done with tests_still_failing: true"
                )

            output, test_res, lint_res = _dispatch_tool(
                toolbox,
                tool_name,
                args,
                allowed_tools=allowed_tools,
                allowed_write_files=allowed_write_files,
                allowed_read_files=allowed_read_files,
                lint_files=lint_files,
            )
            if agent == "scout":
                if tool_name == "run_tests":
                    scout_ran_tests = True
                elif tool_name == "run_command":
                    scout_ran_repro_cmd = True
            if tool_name == "write_file":
                edited_files.append(str(args["path"]))
                worker_wrote_file = True
                worker_tested_after_write = False
            if tool_name == "run_tests":
                worker_tested_after_write = True
                if agent == "worker" and worker_wrote_file and test_res == "passed":
                    output += (
                        "\n[Tests passed! Return action='done' immediately. "
                        "Do NOT read more files or run extra commands.]"
                    )
                if agent == "worker" and worker_wrote_file and test_res == "failed":
                    worker_failed_test_attempts += 1
                    if worker_failed_test_attempts >= max_failed_attempts:
                        output += (
                            f"\n[Max {max_failed_attempts} failed test attempts reached; return done with "
                            '{"edited_files":[...],"fix_summary":"...","tests_still_failing":true}.]'
                        )
            if test_res is not None:
                last_test_result = test_res
                step_test_result = test_res
            if lint_res is not None:
                last_lint_passed = lint_res

            step_tools.append({"tool": tool_name, "args": args, "ok": True})
            history.append(f"Step {step_num} [{tool_name}]:\n{output}")

        except (json.JSONDecodeError, KeyError, TypeError, ValueError, ToolError) as exc:
            step_tools.append({"error": str(exc)})
            if agent == "worker" and worker_wrote_file and last_test_result == "passed":
                if not worker_post_pass_retried:
                    worker_post_pass_retried = True
                    history.append(
                        f"Step {step_num} ERROR: {exc}. Tests already passed; return action='done' now."
                    )
                else:
                    quoted_ed = " ".join(shlex.quote(f) for f in edited_files)
                    if (toolbox.repo_path / ".venv" / "bin" / "ruff").is_file() or shutil.which("ruff"):
                        toolbox.run_command(f"ruff check --fix {quoted_ed}")
                    lint_res = toolbox.run_lint(edited_files)
                    if lint_res.passed:
                        step_tools.append({"auto_done": "tests_and_lint_passed_after_retry"})
                        logger.log_step(
                            run_id=run_id,
                            step_num=step_num,
                            agent=agent,
                            prompt=prompt,
                            model=reply.model,
                            input_tokens=reply.input_tokens,
                            output_tokens=reply.output_tokens,
                            latency_ms=reply.latency_ms,
                            cost_inr=reply.cost_inr,
                            tool_calls=step_tools,
                            test_result=last_test_result,
                        )
                        return {
                            "edited_files": sorted(set(edited_files)),
                            "fix_summary": "Applied fix; affected tests and ruff check passed.",
                        }, {
                            **totals,
                            "last_test_result": last_test_result,
                            "last_lint_passed": True,
                            "edited_files": edited_files,
                        }
                    history.append(f"Step {step_num} ERROR: {exc}\n{lint_res.format()}")
            else:
                history.append(f"Step {step_num} ERROR: {exc}")

        logger.log_step(
            run_id=run_id,
            step_num=step_num,
            agent=agent,
            prompt=prompt,
            model=reply.model,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            latency_ms=reply.latency_ms,
            cost_inr=reply.cost_inr,
            tool_calls=step_tools,
            test_result=step_test_result,
        )

    raise RuntimeError(f"{agent} exceeded max_steps ({max_steps}) without completing")


_LOC_STOPWORDS = frozenset(
    {"output", "formatted", "incorrectly", "sequence", "empty", "raises", "instead", "returns"}
)


def _find_symbol_locations(repo_path: Path, files: list[str], issue_text: str) -> list[str]:
    terms = sorted(
        {
            t.lower()
            for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", issue_text)
            if t.lower() not in _LOC_STOPWORDS
        },
        key=lambda t: ("_" in t, len(t)),
        reverse=True,
    )
    scored: list[tuple[int, str]] = []
    for rel in files:
        path = (repo_path / rel).resolve()
        if not path.is_file():
            continue
        enclosing = "module"
        for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith(("def ", "async def ", "class ")):
                enclosing = stripped.split("(", 1)[0].split(":", 1)[0]
            low = line.lower()
            matched = [term for term in terms[:8] if term in low]
            if matched:
                best = max(matched, key=lambda t: (100 if "_" in t else 0) + len(t))
                def_bonus = 50 if stripped.startswith(("def ", "async def ", "class ")) else 0
                score = (100 if "_" in best else 0) + len(best) + def_bonus
                scored.append((score, f"{rel}:{lineno} ({enclosing}) {stripped[:80]}"))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [entry for _, entry in scored[:12]]


def run_pipeline(
    repo_path: str | Path,
    issue_text: str,
    *,
    router: LLMRouter | None = None,
    db_path: str | Path | None = None,
    max_steps: int = 10,
    worker_max_steps: int | None = None,
    max_failed_attempts: int = 2,
    use_memory: bool = True,
    expected_files: list[str] | None = None,
    affected_tests: list[str] | None = None,
    require_worker_tests: bool = True,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> PipelineResult:
    toolbox = RepoToolbox(repo_path)
    py_files = [p for p in toolbox.repo_path.rglob("*.py") if ".venv" not in p.parts]
    if not py_files:
        raise ValueError(f"No Python files found in repository: {toolbox.repo_path}")

    active_router = router or RouterClient()
    active_db = db_path or Path(__file__).resolve().parent / "app.db"
    active_logger = StepLogger(active_db, on_step=on_step)
    memory = FixMemory(active_db)
    run_id = uuid.uuid4().hex[:12]

    recalled = memory.recall(issue_text, repo=str(toolbox.repo_path), limit=3) if use_memory else []
    recall_block = f"{format_recall(recalled)}\n\n" if recalled else ""

    known_tests = [str(p) for p in (affected_tests or [])]
    known_expected = [str(p) for p in (expected_files or [])]
    scout_allowed_reads = (
        set(known_tests) | set(known_expected) if (known_tests or known_expected) else None
    )

    # 1. SCOUT: inspect repo, read relevant files, reproduce bug. No writes allowed.
    if known_tests:
        scout_goals = (
            f"Known affected_tests: {json.dumps(known_tests)}\n"
            f"Known expected_files: {json.dumps(known_expected)}\n\n"
            "Goals:\n"
            "1. FIRST run run_tests on affected_tests before reading any files.\n"
            "2. If run_tests fails, search expected_files (via python -c or read_file) for exact file + function + line numbers, then return done.\n"
            "3. If run_tests passes, run ONE reproduction command via run_command, then return done.\n"
            "4. Only read files in affected_tests + expected_files. Do NOT edit any files.\n"
            "5. Return:\n"
            '{"action":"done","result":{"reproduced":true|false,"reproduction_command":"...",'
            '"reproduction_output":"...","relevant_files":["..."],"affected_tests":["..."],"locations":["file:line func"],"summary":"..."}}'
        )
    else:
        scout_goals = (
            "Goals:\n"
            "1. List Python files in the repo using run_command (excluding .git and .venv).\n"
            "2. Read only the directly relevant file(s) using read_file.\n"
            "3. Reproduce the bug with a small python script via run_command, and/or run the failing test via run_tests.\n"
            "4. Do NOT edit any files.\n"
            "5. As soon as the bug is reproduced, immediately return:\n"
            '{"action":"done","result":{"reproduced":true|false,"reproduction_command":"...",'
            '"reproduction_output":"...","relevant_files":["..."],"affected_tests":["..."],"summary":"..."}}'
        )

    scout_instructions = f"Issue:\n{issue_text}\n\n{recall_block}{scout_goals}"
    scout_res, scout_meta = _run_agent_loop(
        run_id=run_id,
        agent="scout",
        instructions=scout_instructions,
        router=active_router,
        toolbox=toolbox,
        logger=active_logger,
        allowed_tools={"read_file", "run_command", "run_tests"},
        allowed_read_files=scout_allowed_reads,
        require_tests_first=bool(known_tests),
        max_steps=max_steps,
    )

    total_cost = scout_meta["cost_inr"]
    total_in = scout_meta["input_tokens"]
    total_out = scout_meta["output_tokens"]

    reproduced = bool(scout_res.get("reproduced"))
    relevant_files = [str(p) for p in (scout_res.get("relevant_files") or known_expected)]
    resolved_tests = [str(p) for p in (scout_res.get("affected_tests") or known_tests)]
    if not reproduced or not relevant_files:
        summary = str(scout_res.get("summary") or "Scout could not reproduce the bug; stopping.")
        memory.save(
            run_id=run_id,
            repo=str(toolbox.repo_path),
            issue_text=issue_text,
            status="not_reproduced",
            relevant_files=relevant_files,
            fix_summary="",
            edited_files=[],
            before_tests="not_run",
            after_tests="not_run",
            cost_inr=round(total_cost, 6),
        )
        return PipelineResult(
            run_id=run_id,
            status="not_reproduced",
            ship=False,
            reproduced=False,
            relevant_files=relevant_files,
            message=summary,
            total_cost_inr=round(total_cost, 6),
            total_input_tokens=total_in,
            total_output_tokens=total_out,
        )

    before_target = " ".join(resolved_tests)
    before_res = toolbox.run_tests(before_target)
    before_summary = f"{'PASSED' if before_res.passed else 'FAILED'} (exit={before_res.exit_code})"

    # 2. WORKER: edit only Scout-identified files with the smallest fix.
    scout_locs = [str(x) for x in (scout_res.get("locations") or [])]
    extra_locs = _find_symbol_locations(toolbox.repo_path, relevant_files, issue_text)
    merged_locs = list(dict.fromkeys([*scout_locs, *extra_locs]))[:12]
    loc_block = "Exact locations:\n" + "\n".join(f"- {loc}" for loc in merged_locs) + "\n" if merged_locs else ""
    worker_instructions = (
        f"Issue:\n{issue_text}\n\n"
        f"Scout summary: {scout_res.get('summary', '')}\n"
        f"Reproduction command: {scout_res.get('reproduction_command', '')}\n"
        f"Reproduction output: {scout_res.get('reproduction_output', '')}\n"
        f"Allowed files to edit: {json.dumps(relevant_files)}\n"
        f"Affected tests: {json.dumps(resolved_tests)}\n"
        f"{loc_block}\n"
        "Goals:\n"
        "1. Read ONLY the exact line range around the locations above with read_file (do not scan whole large files).\n"
        "2. Apply the smallest fix using write_file ONLY on Scout's relevant_files (keep edited lines <= 88 chars).\n"
        "3. Run 'ruff check --fix <edited_files>' and run_tests on affected_tests, read any failing test output, and edit again if any test or lint fails.\n"
        "4. As soon as run_tests passes with no failures, IMMEDIATELY return action='done' (do NOT re-check, run cd, or do extra reads). "
        f"If tests still fail after {max_failed_attempts} failed attempts, return "
        '{"action":"done","result":{"edited_files":["..."],"fix_summary":"...","tests_still_failing":true}}.'
    )
    worker_res, worker_meta = _run_agent_loop(
        run_id=run_id,
        agent="worker",
        instructions=worker_instructions,
        router=active_router,
        toolbox=toolbox,
        logger=active_logger,
        allowed_tools={"read_file", "write_file", "run_command", "run_tests"},
        allowed_write_files=set(relevant_files),
        require_worker_tests=require_worker_tests,
        max_failed_attempts=max_failed_attempts,
        max_steps=worker_max_steps or max_steps,
    )

    total_cost += worker_meta["cost_inr"]
    total_in += worker_meta["input_tokens"]
    total_out += worker_meta["output_tokens"]
    edited_files = sorted(set(worker_meta["edited_files"]) or set(worker_res.get("edited_files") or []))
    fix_summary = str(worker_res.get("fix_summary") or "")

    # 3. VERIFIER: run affected pytest suite + lint only edited files. No green tests, no ship.
    lint_targets = " ".join(shlex.quote(f) for f in edited_files) if edited_files else "."
    verifier_instructions = (
        f"Issue:\n{issue_text}\n\n"
        f"Edited files: {json.dumps(edited_files)}\n"
        f"Affected tests: {json.dumps(resolved_tests)}\n"
        f"Before tests: {before_summary}\n\n"
        "Goals:\n"
        "1. Run affected tests with run_tests.\n"
        f"2. Run linter ONLY on edited files with run_command ('ruff check {lint_targets}').\n"
        "3. Do NOT edit files or re-investigate; immediately return done (with ship=false if tests or lint failed):\n"
        '{"action":"done","result":{"tests_passed":true|false,"lint_passed":true|false,'
        '"before_summary":"...","after_summary":"...","ship":true|false}}'
    )
    try:
        verifier_res, verifier_meta = _run_agent_loop(
            run_id=run_id,
            agent="verifier",
            instructions=verifier_instructions,
            router=active_router,
            toolbox=toolbox,
            logger=active_logger,
            allowed_tools={"read_file", "run_command", "run_tests"},
            lint_files=edited_files,
            max_steps=max_steps,
        )
        total_cost += verifier_meta["cost_inr"]
        total_in += verifier_meta["input_tokens"]
        total_out += verifier_meta["output_tokens"]
        after_ok = verifier_meta["last_test_result"] == "passed"
        lint_ok = bool(verifier_meta["last_lint_passed"])
        after_summary = str(verifier_res.get("after_summary") or ("PASSED" if after_ok else "FAILED"))
    except RuntimeError as exc:
        after_res = toolbox.run_tests(before_target)
        lint_res = toolbox.run_lint(edited_files)
        after_ok = after_res.passed
        lint_ok = lint_res.passed
        after_summary = f"{'PASSED' if after_ok else 'FAILED'} (exit={after_res.exit_code}); {exc}"

    ship = after_ok and lint_ok
    status = "shipped" if ship else "verification_failed"
    memory.save(
        run_id=run_id,
        repo=str(toolbox.repo_path),
        issue_text=issue_text,
        status=status,
        relevant_files=relevant_files,
        fix_summary=fix_summary,
        edited_files=edited_files,
        before_tests=before_summary,
        after_tests=after_summary,
        cost_inr=round(total_cost, 6),
    )
    return PipelineResult(
        run_id=run_id,
        status=status,
        ship=ship,
        reproduced=True,
        relevant_files=relevant_files,
        edited_files=edited_files,
        before_tests=before_summary,
        after_tests=after_summary,
        lint_passed=lint_ok,
        message="Fix verified and shipped." if ship else "Verification failed; no ship.",
        total_cost_inr=round(total_cost, 6),
        total_input_tokens=total_in,
        total_output_tokens=total_out,
    )
