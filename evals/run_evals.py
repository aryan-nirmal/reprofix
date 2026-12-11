from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import (
    DEFAULT_ROUTER_URL,
    LLMRouter,
    RouterClient,
    RouterError,
    run_pipeline,
)
from storage import DEFAULT_DB_PATH
from tools import RepoToolbox

DEFAULT_BUGS_PATH = Path(__file__).resolve().parent / "bugs.json"
DEFAULT_RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


def _check_router_alive(router_url: str) -> None:
    parsed = urlparse(router_url)
    health_url = f"{parsed.scheme}://{parsed.netloc}/stats"
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(health_url)
        if resp.status_code >= 500:
            raise RouterError(f"llm-router at {health_url} returned HTTP {resp.status_code}")
    except httpx.HTTPError as exc:
        raise RouterError(
            f"llm-router is not reachable at {router_url}. Start it first; refusing fake fallback: {exc}"
        ) from exc


def _git_head(repo_path: Path) -> str | None:
    if not (repo_path / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_path,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _reset_repo_to_bug(entry: dict[str, Any]) -> None:
    fix_commit = entry.get("fix_commit")
    if not fix_commit:
        return
    repo_path = Path(entry["repo_path"])
    subprocess.run(
        ["git", "checkout", "--force", f"{fix_commit}~1"],
        cwd=repo_path,
        capture_output=True,
        text=True,
        check=True,
    )
    subprocess.run(
        ["git", "clean", "-fd", "-e", ".venv"],
        cwd=repo_path,
        capture_output=True,
        text=True,
        check=True,
    )
    test_ref = entry.get("test_ref") or fix_commit
    affected_tests = entry.get("affected_tests") or []
    if affected_tests:
        subprocess.run(
            ["git", "checkout", test_ref, "--", *affected_tests],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True,
        )


def _restore_repo(repo_path: Path, ref: str) -> None:
    subprocess.run(
        ["git", "checkout", "--force", ref],
        cwd=repo_path,
        capture_output=True,
        text=True,
        check=True,
    )
    subprocess.run(
        ["git", "clean", "-fd", "-e", ".venv"],
        cwd=repo_path,
        capture_output=True,
        text=True,
        check=True,
    )


def _max_step_id(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    with sqlite3.connect(db_path) as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='step_logs'"
        ).fetchone()
        if not exists:
            return 0
        row = conn.execute("SELECT COALESCE(MAX(id), 0) FROM step_logs").fetchone()
    return int(row[0]) if row else 0


def _step_summary_after(db_path: Path, prev_max_id: int) -> dict[str, Any]:
    if not db_path.exists():
        return {"cost_inr": 0.0, "model_used_most": "none", "reproduced": False, "run_id": "", "verifier_passed": False}
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT run_id, agent, model, cost_inr, test_result FROM step_logs WHERE id > ? ORDER BY id",
            (prev_max_id,),
        ).fetchall()
    if not rows:
        return {"cost_inr": 0.0, "model_used_most": "none", "reproduced": False, "run_id": "", "verifier_passed": False}
    counts = Counter(row["model"] for row in rows)
    model_used_most = counts.most_common(1)[0][0]
    total_cost = round(sum(float(row["cost_inr"]) for row in rows), 6)
    reproduced = any(row["agent"] in {"worker", "verifier"} for row in rows)
    verifier_tests = [row["test_result"] for row in rows if row["agent"] == "verifier" and row["test_result"] != "not_run"]
    verifier_passed = bool(verifier_tests and verifier_tests[-1] == "passed")
    return {
        "cost_inr": total_cost,
        "model_used_most": model_used_most,
        "reproduced": reproduced,
        "run_id": str(rows[0]["run_id"]),
        "verifier_passed": verifier_passed,
    }


def _build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    for r in results:
        if str(r.get("before_tests", "")).startswith("PASSED"):
            r["status"] = "invalid_before_passed"
            r["fixed"] = False
            r["reproduced"] = False
            r["tests_pass_after"] = False
    total = len(results)
    reproduced_count = sum(1 for r in results if r["reproduced"])
    fixed_count = sum(1 for r in results if r["fixed"])
    tests_pass_after = sum(1 for r in results if r["tests_pass_after"])
    total_cost = round(sum(float(r["cost_inr"]) for r in results), 6)
    fixed_cost = sum(float(r["cost_inr"]) for r in results if r["fixed"])
    avg_cost_per_fix = round(fixed_cost / fixed_count, 6) if fixed_count else 0.0
    avg_time_s = round(sum(float(r["time_s"]) for r in results) / total, 2) if total else 0.0
    return {
        "total": total,
        "reproduced": reproduced_count,
        "fixed": fixed_count,
        "tests_pass_after": tests_pass_after,
        "avg_cost_per_fix_inr": avg_cost_per_fix,
        "total_cost_inr": total_cost,
        "avg_time_s": avg_time_s,
    }


def _print_scoreboard(summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    total = summary["total"]
    print("\n=== Reprofix Eval Scoreboard ===")
    print(f"reproduced:           {summary['reproduced']} / {total}")
    print(f"fixed / shipped:      {summary['fixed']} / {total}")
    print(f"tests pass after:     {summary['tests_pass_after']} / {total}")
    print(f"avg cost per fix:     ₹{summary['avg_cost_per_fix_inr']:.6f}")
    print(f"total cost:           ₹{summary['total_cost_inr']:.6f}")
    print(f"avg time per bug:     {summary['avg_time_s']:.2f}s")
    print()
    header = f"{'id':<18} {'repro':<6} {'ship':<6} {'before':<18} {'after':<28} {'cost (INR)':<12} {'time':<7} {'model'}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['id']:<18} "
            f"{r['reproduced']!s:<6} "
            f"{r['fixed']!s:<6} "
            f"{r['before_tests'][:16]:<18} "
            f"{r['after_tests'][:26]:<28} "
            f"₹{r['cost_inr']:<11.6f} "
            f"{r['time_s']:<6.1f}s "
            f"{r['model_used_most']}"
        )


def run_evals(
    *,
    bugs_path: str | Path = DEFAULT_BUGS_PATH,
    results_path: str | Path = DEFAULT_RESULTS_PATH,
    db_path: str | Path = DEFAULT_DB_PATH,
    router_url: str = DEFAULT_ROUTER_URL,
    router: LLMRouter | None = None,
    max_steps: int = 12,
    resume: bool = False,
) -> dict[str, Any]:
    if router is None:
        _check_router_alive(router_url)
    active_router: LLMRouter = router or RouterClient(router_url)
    active_db = Path(db_path)
    bugs: list[dict[str, Any]] = json.loads(Path(bugs_path).read_text(encoding="utf-8"))

    original_heads: dict[Path, str] = {}
    for entry in bugs:
        repo_p = Path(entry["repo_path"])
        if repo_p not in original_heads and (head := _git_head(repo_p)) is not None:
            original_heads[repo_p] = head

    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    out_file = Path(results_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if resume and out_file.is_file():
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        results = list(existing.get("results") or [])
        seen_ids = {str(r["id"]) for r in results}

    try:
        for idx, entry in enumerate(bugs, start=1):
            bug_id = str(entry["id"])
            if bug_id in seen_ids:
                continue
            repo_path = Path(entry["repo_path"])
            issue_text = str(entry["issue_text"])
            print(f"[{idx}/{len(bugs)}] Running {bug_id} ({repo_path.name})...", flush=True)

            _reset_repo_to_bug(entry)
            affected_tests = [str(p) for p in (entry.get("affected_tests") or [])]
            expected_files = [str(p) for p in (entry.get("expected_files") or [])]
            if affected_tests:
                pre_res = RepoToolbox(repo_path).run_tests(" ".join(affected_tests))
                if pre_res.passed:
                    record = {
                        "id": bug_id,
                        "repo_path": str(repo_path),
                        "run_id": "",
                        "status": "invalid_before_passed",
                        "reproduced": False,
                        "fixed": False,
                        "tests_pass_after": False,
                        "before_tests": f"PASSED (exit={pre_res.exit_code})",
                        "after_tests": "skipped (before_tests passed)",
                        "cost_inr": 0.0,
                        "time_s": 0.0,
                        "model_used_most": "none",
                    }
                    results.append(record)
                    payload = {"summary": _build_summary(results), "results": results}
                    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    continue

            prev_max_id = _max_step_id(active_db)
            t0 = time.perf_counter()

            try:
                res = run_pipeline(
                    repo_path,
                    issue_text,
                    router=active_router,
                    db_path=active_db,
                    max_steps=max_steps,
                    worker_max_steps=entry.get("worker_max_steps"),
                    max_failed_attempts=int(entry.get("max_failed_attempts", 2)),
                    use_memory=True,
                    expected_files=expected_files or None,
                    affected_tests=affected_tests or None,
                )
                elapsed = round(time.perf_counter() - t0, 2)
                step_info = _step_summary_after(active_db, prev_max_id)
                invalid_before = res.before_tests.startswith("PASSED")
                record = {
                    "id": bug_id,
                    "repo_path": str(repo_path),
                    "run_id": res.run_id,
                    "status": "invalid_before_passed" if invalid_before else res.status,
                    "reproduced": False if invalid_before else res.reproduced,
                    "fixed": False if invalid_before else bool(res.ship),
                    "tests_pass_after": (
                        False if invalid_before else bool(res.ship or step_info["verifier_passed"])
                    ),
                    "before_tests": res.before_tests,
                    "after_tests": (
                        "skipped (before_tests passed)" if invalid_before else res.after_tests
                    ),
                    "cost_inr": res.total_cost_inr,
                    "time_s": elapsed,
                    "model_used_most": step_info["model_used_most"],
                }
            except (RouterError, RuntimeError) as exc:
                is_router_err = isinstance(exc, RouterError)
                if is_router_err and "Failed to reach llm-router" in str(exc):
                    raise
                elapsed = round(time.perf_counter() - t0, 2)
                step_info = _step_summary_after(active_db, prev_max_id)
                record = {
                    "id": bug_id,
                    "repo_path": str(repo_path),
                    "run_id": step_info["run_id"],
                    "status": "router_failure" if is_router_err else "error",
                    "reproduced": step_info["reproduced"],
                    "fixed": False,
                    "tests_pass_after": False,
                    "before_tests": "not_run",
                    "after_tests": f"{'router_failure' if is_router_err else 'error'}: {exc}",
                    "cost_inr": step_info["cost_inr"],
                    "time_s": elapsed,
                    "model_used_most": step_info["model_used_most"],
                }

            results.append(record)
            payload = {"summary": _build_summary(results), "results": results}
            out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    finally:
        for repo_p, head in original_heads.items():
            _restore_repo(repo_p, head)

    summary = _build_summary(results)
    payload = {"summary": summary, "results": results}
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _print_scoreboard(summary, results)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Reprofix evals.")
    parser.add_argument("--resume", action="store_true", help="Skip bug IDs already in results.json")
    cli_args = parser.parse_args()
    try:
        run_evals(resume=cli_args.resume)
    except RouterError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
