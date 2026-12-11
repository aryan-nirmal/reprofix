from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as cli_main
from agents import RouterClient, RouterReply, run_pipeline
from storage import StepLogger
from tools import RepoToolbox, ToolError


def _make_buggy_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "sample_repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "calc.py").write_text(
        "def divide(a: float, b: float) -> float:\n"
        "    return a * b\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from calc import divide\n\n\n"
        "def test_divide() -> None:\n"
        "    assert divide(10, 2) == 5\n",
        encoding="utf-8",
    )
    return repo


class ScriptedRouter:
    """Fake llm-router returning scripted JSON actions per agent phase."""

    def __init__(self, scripts: dict[str, list[tuple[str, dict]]]) -> None:
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.prompts: list[tuple[str, str]] = []

    def chat(self, prompt: str) -> RouterReply:
        if "You are the SCOUT agent" in prompt:
            agent = "scout"
        elif "You are the WORKER agent" in prompt:
            agent = "worker"
        elif "You are the VERIFIER agent" in prompt:
            agent = "verifier"
        else:
            raise AssertionError(f"Unknown agent prompt: {prompt[:120]}")

        self.prompts.append((agent, prompt))
        model, payload = self.scripts[agent].pop(0)
        return RouterReply(
            response=json.dumps(payload),
            model=model,
            input_tokens=120,
            output_tokens=45,
            latency_ms=11.5,
            cost_inr=0.004155,
        )


def test_end_to_end_scout_worker_verifier_ships_and_logs_sqlite(tmp_path: Path) -> None:
    repo = _make_buggy_repo(tmp_path)
    db_path = tmp_path / "app.db"

    router = ScriptedRouter(
        {
            "scout": [
                (
                    "sarvam-105b",
                    {"action": "tool", "tool": "run_command", "args": {"command": "ls -la"}},
                ),
                (
                    "sarvam-105b",
                    {"action": "tool", "tool": "read_file", "args": {"path": "calc.py"}},
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "tool",
                        "tool": "run_command",
                        "args": {
                            "command": f'"{sys.executable}" -c "from calc import divide; assert divide(10, 2) == 5"'
                        },
                    },
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "done",
                        "result": {
                            "reproduced": True,
                            "reproduction_command": "python -c 'from calc import divide; assert divide(10, 2) == 5'",
                            "reproduction_output": "AssertionError",
                            "relevant_files": ["calc.py"],
                            "affected_tests": ["tests/test_calc.py"],
                            "summary": "divide() multiplies instead of dividing.",
                        },
                    },
                ),
            ],
            "worker": [
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "tool",
                        "tool": "write_file",
                        "args": {
                            "path": "calc.py",
                            "content": (
                                "def divide(a: float, b: float) -> float:\n"
                                "    return a / b\n"
                            ),
                        },
                    },
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "tool",
                        "tool": "run_tests",
                        "args": {"target": "tests/test_calc.py"},
                    },
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "done",
                        "result": {
                            "edited_files": ["calc.py"],
                            "fix_summary": "Changed multiplication to division in divide().",
                        },
                    },
                ),
            ],
            "verifier": [
                (
                    "glm5.3-flash",
                    {
                        "action": "tool",
                        "tool": "run_tests",
                        "args": {"target": "tests/test_calc.py"},
                    },
                ),
                (
                    "sarvam-105b",
                    {
                        "action": "tool",
                        "tool": "run_command",
                        "args": {"command": f'"{Path(sys.executable).parent / "ruff"}" check .'},
                    },
                ),
                (
                    "sarvam-105b",
                    {
                        "action": "done",
                        "result": {
                            "tests_passed": True,
                            "lint_passed": True,
                            "before_summary": "1 failed",
                            "after_summary": "1 passed",
                            "ship": True,
                        },
                    },
                ),
            ],
        }
    )

    result = run_pipeline(repo, "divide(10, 2) returns 20 instead of 5", router=router, db_path=db_path)

    assert result.status == "shipped"
    assert result.ship is True
    assert result.reproduced is True
    assert result.relevant_files == ["calc.py"]
    assert result.edited_files == ["calc.py"]
    assert result.before_tests.startswith("FAILED")
    assert result.after_tests == "1 passed"
    assert result.lint_passed is True
    assert "return a / b" in (repo / "calc.py").read_text(encoding="utf-8")

    rows = StepLogger(db_path).get_run_rows(result.run_id)
    assert len(rows) == 10
    assert [r["agent"] for r in rows] == [
        "scout",
        "scout",
        "scout",
        "scout",
        "worker",
        "worker",
        "worker",
        "verifier",
        "verifier",
        "verifier",
    ]
    assert any(r["test_result"] == "passed" for r in rows if r["agent"] == "verifier")
    assert all(r["model"] in {"sarvam-105b", "deepseekv4.1-flash-1017", "glm5.3-flash"} for r in rows)

    with sqlite3.connect(db_path) as conn:
        cols = {info[1] for info in conn.execute("PRAGMA table_info(step_logs)").fetchall()}
    assert {
        "agent",
        "prompt",
        "model",
        "input_tokens",
        "output_tokens",
        "latency_ms",
        "cost_inr",
        "tool_calls",
        "test_result",
    }.issubset(cols)


def test_scout_cannot_reproduce_stops_without_editing(tmp_path: Path) -> None:
    repo = _make_buggy_repo(tmp_path)
    original_calc = (repo / "calc.py").read_text(encoding="utf-8")

    router = ScriptedRouter(
        {
            "scout": [
                (
                    "sarvam-105b",
                    {"action": "tool", "tool": "read_file", "args": {"path": "calc.py"}},
                ),
                (
                    "sarvam-105b",
                    {
                        "action": "done",
                        "result": {
                            "reproduced": False,
                            "reproduction_command": "",
                            "reproduction_output": "",
                            "relevant_files": ["calc.py"],
                            "affected_tests": [],
                            "summary": "Could not reproduce reported issue.",
                        },
                    },
                ),
            ],
            "worker": [],
            "verifier": [],
        }
    )

    result = run_pipeline(repo, "Non-reproducible bug", router=router, db_path=tmp_path / "app.db")

    assert result.status == "not_reproduced"
    assert result.ship is False
    assert result.reproduced is False
    assert all(agent == "scout" for agent, _ in router.prompts)
    assert (repo / "calc.py").read_text(encoding="utf-8") == original_calc


def test_toolbox_blocks_unscouted_write_and_path_traversal(tmp_path: Path) -> None:
    repo = _make_buggy_repo(tmp_path)
    toolbox = RepoToolbox(repo)

    with pytest.raises(ToolError, match="Write blocked"):
        toolbox.write_file("tests/test_calc.py", "# nope", allowed_files={"calc.py"})

    with pytest.raises(ToolError, match="escapes repository root"):
        toolbox.read_file("../outside.txt")

    msg = toolbox.write_file(
        "calc.py",
        old_text="return a * b",
        new_text="return a / b",
        allowed_files={"calc.py"},
    )
    assert "Patched calc.py" in msg
    assert "return a / b" in (repo / "calc.py").read_text(encoding="utf-8")


def test_verifier_failing_tests_blocks_ship(tmp_path: Path) -> None:
    repo = _make_buggy_repo(tmp_path)

    router = ScriptedRouter(
        {
            "scout": [
                (
                    "sarvam-105b",
                    {
                        "action": "done",
                        "result": {
                            "reproduced": True,
                            "reproduction_command": "pytest",
                            "reproduction_output": "AssertionError",
                            "relevant_files": ["calc.py"],
                            "affected_tests": ["tests/test_calc.py"],
                            "summary": "Bug confirmed.",
                        },
                    },
                )
            ],
            "worker": [
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "tool",
                        "tool": "write_file",
                        "args": {
                            "path": "calc.py",
                            "content": (
                                "def divide(a: float, b: float) -> float:\n"
                                "    return a + b\n"
                            ),
                        },
                    },
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "done",
                        "result": {"edited_files": ["calc.py"], "fix_summary": "Still wrong."},
                    },
                ),
            ],
            "verifier": [
                (
                    "glm5.3-flash",
                    {"action": "tool", "tool": "run_tests", "args": {"target": "tests/test_calc.py"}},
                ),
                (
                    "sarvam-105b",
                    {
                        "action": "tool",
                        "tool": "run_command",
                        "args": {"command": f'"{Path(sys.executable).parent / "ruff"}" check .'},
                    },
                ),
                (
                    "sarvam-105b",
                    {
                        "action": "done",
                        "result": {
                            "tests_passed": False,
                            "lint_passed": True,
                            "before_summary": "1 failed",
                            "after_summary": "1 failed",
                            "ship": False,
                        },
                    },
                ),
            ],
        }
    )

    result = run_pipeline(
        repo,
        "divide broken",
        router=router,
        db_path=tmp_path / "app.db",
        require_worker_tests=False,
    )
    assert result.status == "verification_failed"
    assert result.ship is False


def test_router_client_calls_local_llm_router_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.read().decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "response": '{"action":"done","result":{}}',
                "model": "sarvam-105b",
                "routing_reason": "Easy prompt",
                "input_tokens": 20,
                "output_tokens": 10,
                "latency_ms": 5.2,
                "cost_inr": 0.00045,
                "cache_hit": False,
                "fallback_used": False,
            },
        )

    real_client = httpx.Client

    class PatchedClient(real_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", PatchedClient)

    reply = RouterClient().chat("hello router")
    assert captured["url"] == "http://localhost:8000/v1/chat"
    assert captured["body"] == {"prompt": "hello router"}
    assert reply.model == "sarvam-105b"
    assert reply.cost_inr == pytest.approx(0.00045)


def test_cli_main_returns_nonzero_on_invalid_repo(tmp_path: Path) -> None:
    code = cli_main.main(["--repo", str(tmp_path / "missing"), "--issue", "broken"])
    assert code == 1


def test_extract_json_ignores_trailing_extra_objects() -> None:
    from agents import _extract_json

    raw = 'First note {"not_an_action": 1}\n{"action":"tool","tool":"read_file","args":{"path":"a.py"}}\n{"extra":1}'
    assert _extract_json(raw) == {
        "action": "tool",
        "tool": "read_file",
        "args": {"path": "a.py"},
    }


def _make_divide_fix_router() -> ScriptedRouter:
    return ScriptedRouter(
        {
            "scout": [
                (
                    "sarvam-105b",
                    {
                        "action": "done",
                        "result": {
                            "reproduced": True,
                            "reproduction_command": "pytest",
                            "reproduction_output": "AssertionError: 20 != 5",
                            "relevant_files": ["calc.py"],
                            "affected_tests": ["tests/test_calc.py"],
                            "summary": "divide() multiplies instead of dividing.",
                        },
                    },
                )
            ],
            "worker": [
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "tool",
                        "tool": "write_file",
                        "args": {
                            "path": "calc.py",
                            "old_text": "return a * b",
                            "new_text": "return a / b",
                        },
                    },
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "tool",
                        "tool": "run_tests",
                        "args": {"target": "tests/test_calc.py"},
                    },
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "done",
                        "result": {
                            "edited_files": ["calc.py"],
                            "fix_summary": "Changed '*' to '/' in divide().",
                        },
                    },
                ),
            ],
            "verifier": [
                (
                    "glm5.3-flash",
                    {
                        "action": "tool",
                        "tool": "run_tests",
                        "args": {"target": "tests/test_calc.py"},
                    },
                ),
                (
                    "sarvam-105b",
                    {
                        "action": "tool",
                        "tool": "run_command",
                        "args": {"command": f'"{Path(sys.executable).parent / "ruff"}" check .'},
                    },
                ),
                (
                    "sarvam-105b",
                    {
                        "action": "done",
                        "result": {
                            "tests_passed": True,
                            "lint_passed": True,
                            "before_summary": "1 failed",
                            "after_summary": "1 passed",
                            "ship": True,
                        },
                    },
                ),
            ],
        }
    )


def test_shipped_run_saves_fix_memory(tmp_path: Path) -> None:
    repo = _make_buggy_repo(tmp_path)
    db_path = tmp_path / "app.db"
    router = _make_divide_fix_router()

    result = run_pipeline(
        repo,
        "divide(10, 2) returns 20 instead of 5 in calc.py",
        router=router,
        db_path=db_path,
    )
    assert result.ship is True

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM fix_memory").fetchall()

    assert len(rows) == 1
    row = dict(rows[0])
    assert row["run_id"] == result.run_id
    assert row["repo"] == str(repo.resolve())
    assert row["issue_text"] == "divide(10, 2) returns 20 instead of 5 in calc.py"
    assert row["status"] == "shipped"
    assert json.loads(row["relevant_files"]) == ["calc.py"]
    assert row["fix_summary"] == "Changed '*' to '/' in divide()."
    assert json.loads(row["edited_files"]) == ["calc.py"]
    assert row["before_tests"].startswith("FAILED")
    assert row["after_tests"] == "1 passed"
    assert row["cost_inr"] == pytest.approx(result.total_cost_inr)
    assert row["created_at"]


def test_second_run_recalls_first_fix_in_scout_prompt(tmp_path: Path) -> None:
    repo = _make_buggy_repo(tmp_path)
    db_path = tmp_path / "app.db"

    first_res = run_pipeline(
        repo,
        "divide(10, 2) returns 20 instead of 5 in calc.py",
        router=_make_divide_fix_router(),
        db_path=db_path,
    )
    assert first_res.ship is True

    # Re-introduce bug in calc.py and run a similar second issue.
    (repo / "calc.py").write_text(
        "def divide(a: float, b: float) -> float:\n    return a * b\n",
        encoding="utf-8",
    )
    second_router = _make_divide_fix_router()
    second_res = run_pipeline(
        repo,
        "divide returns wrong product instead of quotient in calc.py",
        router=second_router,
        db_path=db_path,
    )
    assert second_res.ship is True

    scout_prompts = [prompt for agent, prompt in second_router.prompts if agent == "scout"]
    assert scout_prompts
    assert "Past similar fixes:" in scout_prompts[0]
    assert "divide(10, 2) returns 20 instead of 5 in calc.py" in scout_prompts[0]
    assert "Changed '*' to '/' in divide()." in scout_prompts[0]
    assert "calc.py" in scout_prompts[0]


def test_no_memory_flag_skips_recall_and_ships(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_buggy_repo(tmp_path)
    db_path = tmp_path / "app.db"

    run_pipeline(
        repo,
        "divide(10, 2) returns 20 instead of 5 in calc.py",
        router=_make_divide_fix_router(),
        db_path=db_path,
    )
    (repo / "calc.py").write_text(
        "def divide(a: float, b: float) -> float:\n    return a * b\n",
        encoding="utf-8",
    )

    second_router = _make_divide_fix_router()
    monkeypatch.setattr(cli_main, "RouterClient", lambda url: second_router)

    exit_code = cli_main.main(
        [
            "--repo",
            str(repo),
            "--issue",
            "divide returns wrong product instead of quotient in calc.py",
            "--db",
            str(db_path),
            "--no-memory",
        ]
    )
    assert exit_code == 0
    scout_prompts = [prompt for agent, prompt in second_router.prompts if agent == "scout"]
    assert scout_prompts
    assert "Past similar fixes:" not in scout_prompts[0]


def test_run_evals_scores_two_scripted_bugs_correctly(tmp_path: Path) -> None:
    from evals.run_evals import run_evals

    repo_ok = _make_buggy_repo(tmp_path / "repo_ok")
    repo_no_repro = _make_buggy_repo(tmp_path / "repo_no_repro")
    bugs_path = tmp_path / "bugs.json"
    results_path = tmp_path / "results.json"
    db_path = tmp_path / "eval_app.db"

    bugs_path.write_text(
        json.dumps(
            [
                {
                    "id": "bug-shipped",
                    "repo_path": str(repo_ok),
                    "issue_text": "divide(10, 2) returns 20 instead of 5",
                    "expected_files": ["calc.py"],
                    "affected_tests": ["tests/test_calc.py"],
                },
                {
                    "id": "bug-not-repro",
                    "repo_path": str(repo_no_repro),
                    "issue_text": "Cannot reproduce phantom issue",
                    "expected_files": ["calc.py"],
                    "affected_tests": ["tests/test_calc.py"],
                },
            ]
        ),
        encoding="utf-8",
    )

    eval_router = ScriptedRouter(
        {
            "scout": [
                (
                    "sarvam-105b",
                    {
                        "action": "done",
                        "result": {
                            "reproduced": True,
                            "reproduction_command": "pytest",
                            "reproduction_output": "AssertionError",
                            "relevant_files": ["calc.py"],
                            "affected_tests": ["tests/test_calc.py"],
                            "summary": "divide multiplies instead of dividing.",
                        },
                    },
                ),
                (
                    "sarvam-105b",
                    {
                        "action": "done",
                        "result": {
                            "reproduced": False,
                            "reproduction_command": "",
                            "reproduction_output": "",
                            "relevant_files": ["calc.py"],
                            "affected_tests": ["tests/test_calc.py"],
                            "summary": "Could not reproduce.",
                        },
                    },
                ),
            ],
            "worker": [
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "tool",
                        "tool": "write_file",
                        "args": {
                            "path": "calc.py",
                            "old_text": "return a * b",
                            "new_text": "return a / b",
                        },
                    },
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "tool",
                        "tool": "run_tests",
                        "args": {"target": "tests/test_calc.py"},
                    },
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "done",
                        "result": {"edited_files": ["calc.py"], "fix_summary": "Fixed divide()."},
                    },
                ),
            ],
            "verifier": [
                (
                    "glm5.3-flash",
                    {"action": "tool", "tool": "run_tests", "args": {"target": "tests/test_calc.py"}},
                ),
                (
                    "sarvam-105b",
                    {
                        "action": "tool",
                        "tool": "run_command",
                        "args": {"command": f'"{Path(sys.executable).parent / "ruff"}" check .'},
                    },
                ),
                (
                    "sarvam-105b",
                    {
                        "action": "done",
                        "result": {
                            "tests_passed": True,
                            "lint_passed": True,
                            "before_summary": "1 failed",
                            "after_summary": "1 passed",
                            "ship": True,
                        },
                    },
                ),
            ],
        }
    )

    payload = run_evals(
        bugs_path=bugs_path,
        results_path=results_path,
        db_path=db_path,
        router=eval_router,
    )
    assert payload["summary"]["total"] == 2
    assert payload["summary"]["reproduced"] == 1
    assert payload["summary"]["fixed"] == 1
    assert payload["summary"]["tests_pass_after"] == 1
    assert payload["results"][0]["status"] == "shipped"
    assert payload["results"][1]["status"] == "not_reproduced"


def test_run_evals_writes_results_json_with_required_fields(tmp_path: Path) -> None:
    from evals.run_evals import run_evals

    repo = _make_buggy_repo(tmp_path / "repo")
    bugs_path = tmp_path / "bugs.json"
    results_path = tmp_path / "results.json"

    bugs_path.write_text(
        json.dumps(
            [
                {
                    "id": "bug-1",
                    "repo_path": str(repo),
                    "issue_text": "divide(10, 2) returns 20 instead of 5",
                    "expected_files": ["calc.py"],
                    "affected_tests": ["tests/test_calc.py"],
                }
            ]
        ),
        encoding="utf-8",
    )

    run_evals(
        bugs_path=bugs_path,
        results_path=results_path,
        db_path=tmp_path / "eval_app.db",
        router=_make_divide_fix_router(),
    )

    assert results_path.is_file()
    saved = json.loads(results_path.read_text(encoding="utf-8"))
    assert {
        "total",
        "reproduced",
        "fixed",
        "tests_pass_after",
        "avg_cost_per_fix_inr",
        "total_cost_inr",
        "avg_time_s",
    }.issubset(saved["summary"].keys())
    row = saved["results"][0]
    assert {
        "id",
        "reproduced",
        "fixed",
        "tests_pass_after",
        "before_tests",
        "after_tests",
        "cost_inr",
        "time_s",
        "model_used_most",
    }.issubset(row.keys())
    assert row["fixed"] is True
    assert row["model_used_most"] in {"sarvam-105b", "deepseekv4.1-flash-1017", "glm5.3-flash"}


def test_scout_runs_run_tests_first(tmp_path: Path) -> None:
    repo = _make_buggy_repo(tmp_path)
    (repo / "unrelated.py").write_text("x = 1\n", encoding="utf-8")
    db_path = tmp_path / "app.db"

    router = ScriptedRouter(
        {
            "scout": [
                # Step 1 tries read_file before run_tests -> blocked by run_tests-first rule
                ("sarvam-105b", {"action": "tool", "tool": "read_file", "args": {"path": "calc.py"}}),
                # Step 2 runs run_tests on affected_tests -> fails
                ("sarvam-105b", {"action": "tool", "tool": "run_tests", "args": {"target": "tests/test_calc.py"}}),
                # Step 3 tries to read unrelated.py -> blocked by allowed_read_files cap
                ("sarvam-105b", {"action": "tool", "tool": "read_file", "args": {"path": "unrelated.py"}}),
                # Step 4 stops exploring and returns done
                (
                    "sarvam-105b",
                    {
                        "action": "done",
                        "result": {
                            "reproduced": True,
                            "reproduction_command": "pytest -q tests/test_calc.py",
                            "reproduction_output": "AssertionError",
                            "relevant_files": ["calc.py"],
                            "affected_tests": ["tests/test_calc.py"],
                            "summary": "Reproduced via affected test.",
                        },
                    },
                ),
            ],
            "worker": [
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "tool", "tool": "write_file", "args": {"path": "calc.py", "old_text": "return a * b", "new_text": "return a / b"}},
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "tool", "tool": "run_tests", "args": {"target": "tests/test_calc.py"}},
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "done", "result": {"edited_files": ["calc.py"], "fix_summary": "Fixed divide()."}},
                ),
            ],
            "verifier": [
                ("glm5.3-flash", {"action": "tool", "tool": "run_tests", "args": {"target": "tests/test_calc.py"}}),
                ("sarvam-105b", {"action": "tool", "tool": "run_command", "args": {"command": f'"{Path(sys.executable).parent / "ruff"}" check calc.py'}}),
                ("sarvam-105b", {"action": "done", "result": {"tests_passed": True, "lint_passed": True, "before_summary": "1 failed", "after_summary": "1 passed", "ship": True}}),
            ],
        }
    )

    res = run_pipeline(
        repo,
        "divide broken",
        router=router,
        db_path=db_path,
        expected_files=["calc.py"],
        affected_tests=["tests/test_calc.py"],
    )
    assert res.ship is True
    scout_rows = [r for r in StepLogger(db_path).get_run_rows(res.run_id) if r["agent"] == "scout"]
    assert "must run run_tests" in scout_rows[0]["tool_calls"]
    assert scout_rows[1]["test_result"] == "failed"
    assert "Read blocked" in scout_rows[2]["tool_calls"]


def test_worker_rereads_failing_output_before_done(tmp_path: Path) -> None:
    repo = _make_buggy_repo(tmp_path)
    db_path = tmp_path / "app.db"

    router = ScriptedRouter(
        {
            "scout": [
                (
                    "sarvam-105b",
                    {
                        "action": "done",
                        "result": {
                            "reproduced": True,
                            "reproduction_command": "pytest",
                            "reproduction_output": "AssertionError",
                            "relevant_files": ["calc.py"],
                            "affected_tests": ["tests/test_calc.py"],
                            "summary": "divide() multiplies.",
                        },
                    },
                )
            ],
            "worker": [
                # Step 1: partial/wrong edit
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "tool", "tool": "write_file", "args": {"path": "calc.py", "old_text": "return a * b", "new_text": "return a + b"}},
                ),
                # Step 2: tries done before running tests -> rejected
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "done", "result": {"edited_files": ["calc.py"], "fix_summary": "Partial."}},
                ),
                # Step 3: runs tests -> fails (12 != 5)
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "tool", "tool": "run_tests", "args": {"target": "tests/test_calc.py"}},
                ),
                # Step 4: tries done while tests still failing -> rejected
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "done", "result": {"edited_files": ["calc.py"], "fix_summary": "Partial."}},
                ),
                # Step 5: reads failure output and edits again
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "tool", "tool": "write_file", "args": {"path": "calc.py", "old_text": "return a + b", "new_text": "return a / b"}},
                ),
                # Step 6: runs tests -> passes
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "tool", "tool": "run_tests", "args": {"target": "tests/test_calc.py"}},
                ),
                # Step 7: done succeeds
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "done", "result": {"edited_files": ["calc.py"], "fix_summary": "Fixed divide()."}},
                ),
            ],
            "verifier": [
                ("glm5.3-flash", {"action": "tool", "tool": "run_tests", "args": {"target": "tests/test_calc.py"}}),
                ("sarvam-105b", {"action": "tool", "tool": "run_command", "args": {"command": f'"{Path(sys.executable).parent / "ruff"}" check calc.py'}}),
                ("sarvam-105b", {"action": "done", "result": {"tests_passed": True, "lint_passed": True, "before_summary": "1 failed", "after_summary": "1 passed", "ship": True}}),
            ],
        }
    )

    res = run_pipeline(repo, "divide broken", router=router, db_path=db_path)
    assert res.ship is True
    worker_prompts = [prompt for agent, prompt in router.prompts if agent == "worker"]
    # Step 4 and Step 5 worker prompts contain the failing run_tests output before the second edit
    assert "assert 12 == 5" in worker_prompts[4]


def test_verifier_lints_only_edited_files(tmp_path: Path) -> None:
    repo = _make_buggy_repo(tmp_path)
    # Untouched file with a ruff F401 unused-import violation
    (repo / "dirty_untouched.py").write_text("import os\n", encoding="utf-8")
    db_path = tmp_path / "app.db"

    res = run_pipeline(repo, "divide broken", router=_make_divide_fix_router(), db_path=db_path)
    assert res.ship is True
    assert res.lint_passed is True


def test_router_client_retries_once_on_null_content(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(502, json={"detail": "sarvam-105b returned empty or null content"})
        return httpx.Response(
            200,
            json={
                "response": '{"action":"done","result":{}}',
                "model": "sarvam-105b",
                "input_tokens": 10,
                "output_tokens": 5,
                "latency_ms": 4.0,
                "cost_inr": 0.0002,
            },
        )

    real_client = httpx.Client

    class PatchedClient(real_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", PatchedClient)
    reply = RouterClient().chat("test")
    assert calls == 2
    assert reply.retried is True


def test_run_evals_marks_invalid_when_before_tests_pass(tmp_path: Path) -> None:
    from evals.run_evals import run_evals

    repo = tmp_path / "clean_repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "calc.py").write_text("def divide(a, b):\n    return a / b\n", encoding="utf-8")
    (repo / "tests" / "test_calc.py").write_text(
        "from calc import divide\n\ndef test_ok():\n    assert divide(10, 2) == 5\n",
        encoding="utf-8",
    )
    bugs_path = tmp_path / "bugs.json"
    results_path = tmp_path / "results.json"
    bugs_path.write_text(
        json.dumps(
            [
                {
                    "id": "already-passing",
                    "repo_path": str(repo),
                    "issue_text": "already works",
                    "expected_files": ["calc.py"],
                    "affected_tests": ["tests/test_calc.py"],
                }
            ]
        ),
        encoding="utf-8",
    )

    payload = run_evals(
        bugs_path=bugs_path,
        results_path=results_path,
        db_path=tmp_path / "app.db",
        router=_make_divide_fix_router(),
    )
    assert payload["summary"]["fixed"] == 0
    assert payload["results"][0]["status"] == "invalid_before_passed"


def test_worker_escape_hatch_returns_done_after_two_failed_attempts(tmp_path: Path) -> None:
    repo = _make_buggy_repo(tmp_path)
    db_path = tmp_path / "app.db"

    router = ScriptedRouter(
        {
            "scout": [
                (
                    "sarvam-105b",
                    {
                        "action": "done",
                        "result": {
                            "reproduced": True,
                            "reproduction_command": "pytest",
                            "reproduction_output": "AssertionError",
                            "relevant_files": ["calc.py"],
                            "affected_tests": ["tests/test_calc.py"],
                            "summary": "divide() multiplies.",
                        },
                    },
                )
            ],
            "worker": [
                # Attempt 1: bad edit -> run_tests fails -> done rejected
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "tool", "tool": "write_file", "args": {"path": "calc.py", "old_text": "return a * b", "new_text": "return a + b"}},
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "tool", "tool": "run_tests", "args": {"target": "tests/test_calc.py"}},
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "done", "result": {"edited_files": ["calc.py"], "fix_summary": "Attempt 1"}},
                ),
                # Attempt 2: still bad edit -> run_tests fails -> done allowed with tests_still_failing
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "tool", "tool": "write_file", "args": {"path": "calc.py", "old_text": "return a + b", "new_text": "return a - b"}},
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "tool", "tool": "run_tests", "args": {"target": "tests/test_calc.py"}},
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {
                        "action": "done",
                        "result": {
                            "edited_files": ["calc.py"],
                            "fix_summary": "Attempted two fixes.",
                            "tests_still_failing": True,
                        },
                    },
                ),
            ],
            "verifier": [
                ("glm5.3-flash", {"action": "tool", "tool": "run_tests", "args": {"target": "tests/test_calc.py"}}),
                ("sarvam-105b", {"action": "tool", "tool": "run_command", "args": {"command": f'"{Path(sys.executable).parent / "ruff"}" check calc.py'}}),
                ("sarvam-105b", {"action": "done", "result": {"tests_passed": False, "lint_passed": True, "before_summary": "1 failed", "after_summary": "1 failed", "ship": False}}),
            ],
        }
    )

    res = run_pipeline(repo, "divide broken", router=router, db_path=db_path, max_steps=12)
    assert res.status == "verification_failed"
    assert res.ship is False
    worker_rows = [r for r in StepLogger(db_path).get_run_rows(res.run_id) if r["agent"] == "worker"]
    assert len(worker_rows) == 6
    assert "attempt 1/2" in worker_rows[2]["tool_calls"] or "worker tests failed" in worker_rows[2]["tool_calls"]


def test_summary_excludes_before_passed_from_shipped_count() -> None:
    from evals.run_evals import _build_summary

    rows = [
        {
            "id": "valid-shipped",
            "status": "shipped",
            "reproduced": True,
            "fixed": True,
            "tests_pass_after": True,
            "before_tests": "FAILED (exit=1)",
            "cost_inr": 0.5,
            "time_s": 10.0,
        },
        {
            "id": "stale-before-passed",
            "status": "shipped",
            "reproduced": True,
            "fixed": True,
            "tests_pass_after": True,
            "before_tests": "PASSED (exit=0)",
            "cost_inr": 0.8,
            "time_s": 20.0,
        },
    ]

    summary = _build_summary(rows)
    assert rows[1]["status"] == "invalid_before_passed"
    assert rows[1]["fixed"] is False
    assert summary["fixed"] == 1
    assert summary["reproduced"] == 1
    assert summary["tests_pass_after"] == 1
    assert summary["avg_cost_per_fix_inr"] == pytest.approx(0.5)


def test_run_command_rejects_disallowed_commands(tmp_path: Path) -> None:
    repo = _make_buggy_repo(tmp_path)
    toolbox = RepoToolbox(repo)
    assert toolbox.run_command("ls -la").passed
    with pytest.raises(ToolError, match="not allowed"):
        toolbox.run_command("curl https://example.com")


def test_worker_post_pass_auto_returns_done_after_one_retry(tmp_path: Path) -> None:
    repo = _make_buggy_repo(tmp_path)
    db_path = tmp_path / "app.db"
    router = ScriptedRouter(
        {
            "scout": [
                (
                    "sarvam-105b",
                    {
                        "action": "done",
                        "result": {
                            "reproduced": True,
                            "reproduction_command": "pytest",
                            "reproduction_output": "AssertionError",
                            "relevant_files": ["calc.py"],
                            "affected_tests": ["tests/test_calc.py"],
                            "summary": "divide() multiplies.",
                        },
                    },
                )
            ],
            "worker": [
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "tool", "tool": "write_file", "args": {"path": "calc.py", "old_text": "return a * b", "new_text": "return a / b"}},
                ),
                (
                    "deepseekv4.1-flash-1017",
                    {"action": "tool", "tool": "run_tests", "args": {"target": "tests/test_calc.py"}},
                ),
                # Step 3: malformed action after tests already passed -> nudged once
                ("glm5.3-flash", {"action": "run_command", "command": "ls"}),
                # Step 4: tries extra read after nudge -> auto-returns done cleanly
                ("deepseekv4.1-flash-1017", {"action": "tool", "tool": "read_file", "args": {"path": "calc.py"}}),
            ],
            "verifier": [
                ("glm5.3-flash", {"action": "tool", "tool": "run_tests", "args": {"target": "tests/test_calc.py"}}),
                ("sarvam-105b", {"action": "tool", "tool": "run_command", "args": {"command": f'"{Path(sys.executable).parent / "ruff"}" check calc.py'}}),
                ("sarvam-105b", {"action": "done", "result": {"tests_passed": True, "lint_passed": True, "before_summary": "1 failed", "after_summary": "1 passed", "ship": True}}),
            ],
        }
    )
    res = run_pipeline(repo, "divide broken", router=router, db_path=db_path)
    assert res.ship is True
    assert res.status == "shipped"


def test_run_evals_records_router_failure_on_502(tmp_path: Path) -> None:
    from agents import RouterError
    from evals.run_evals import run_evals

    repo = _make_buggy_repo(tmp_path / "repo")
    bugs_path = tmp_path / "bugs.json"
    results_path = tmp_path / "results.json"
    bugs_path.write_text(
        json.dumps(
            [
                {
                    "id": "bug-502",
                    "repo_path": str(repo),
                    "issue_text": "divide broken",
                    "expected_files": ["calc.py"],
                    "affected_tests": ["tests/test_calc.py"],
                }
            ]
        ),
        encoding="utf-8",
    )

    class Failing502Router:
        def chat(self, prompt: str) -> RouterReply:
            raise RouterError("llm-router returned HTTP 502: empty or null content")

    payload = run_evals(
        bugs_path=bugs_path,
        results_path=results_path,
        db_path=tmp_path / "app.db",
        router=Failing502Router(),
    )
    assert payload["results"][0]["status"] == "router_failure"
    assert payload["results"][0]["fixed"] is False


def test_cli_live_stream_and_replay_view(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    repo = _make_buggy_repo(tmp_path / "repo")
    db_path = tmp_path / "app.db"
    router = _make_divide_fix_router()
    monkeypatch.setattr(cli_main, "RouterClient", lambda url: router)

    exit_code = cli_main.main(
        [
            "--repo",
            str(repo),
            "--issue",
            "divide(10, 2) returns 20 instead of 5",
            "--db",
            str(db_path),
            "--no-memory",
        ]
    )
    assert exit_code == 0
    live_out = capsys.readouterr().out
    assert "◆ SCOUT" in live_out
    assert "◆ WORKER" in live_out
    assert "◆ VERIFIER" in live_out
    assert "✓ SHIPPED" in live_out

    runs_rc = cli_main.main(["--runs", "--db", str(db_path)])
    assert runs_rc == 0
    runs_out = capsys.readouterr().out
    assert "shipped" in runs_out

    view_rc = cli_main.main(["--view", "--db", str(db_path)])
    assert view_rc == 0
    view_out = capsys.readouterr().out
    assert "◆ SCOUT" in view_out
    assert "✓ SHIPPED" in view_out
    assert "SQLite trace replay" in view_out


def test_cli_view_missing_run_returns_nonzero(tmp_path: Path, capsys) -> None:
    rc = cli_main.main(["--view", "nonexistent123", "--db", str(tmp_path / "empty.db")])
    assert rc == 1
    assert "not found" in capsys.readouterr().out
