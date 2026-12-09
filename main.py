from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agents import DEFAULT_ROUTER_URL, RouterClient, RouterError, run_pipeline
from cli_ui import AgentView, list_recorded_runs, view_recorded_run


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="reprofix",
        description="Reprofix — a self-verifying coding agent. Reproduce first, fix second, prove it.",
    )
    parser.add_argument("--repo", help="Local Python repository path")
    parser.add_argument("--issue", help="GitHub issue text describing the bug")
    parser.add_argument(
        "--router-url",
        default=DEFAULT_ROUTER_URL,
        help=f"llm-router chat endpoint (default: {DEFAULT_ROUTER_URL})",
    )
    parser.add_argument(
        "--db",
        default=str(Path(__file__).resolve().parent / "app.db"),
        help="SQLite database path for step logs (default: reprofix/app.db)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10,
        help="Maximum tool-loop steps per agent (default: 10)",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="Disable fix_memory recall before Scout runs",
    )
    parser.add_argument(
        "--runs",
        action="store_true",
        help="List recent recorded runs from SQLite and exit (offline)",
    )
    parser.add_argument(
        "--view",
        nargs="?",
        const="__latest__",
        default=None,
        metavar="RUN_ID",
        help="Replay a recorded run from SQLite in Claude Code CLI view (default: latest run)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable live step-by-step UI and print compact summary only",
    )
    args = parser.parse_args(argv)
    if not args.runs and args.view is None and (not args.repo or not args.issue):
        parser.error("--repo and --issue are required unless using --runs or --view")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.runs:
        return list_recorded_runs(args.db)
    if args.view is not None:
        return view_recorded_run(args.db, args.view)

    view = None if args.quiet else AgentView()
    if view is not None:
        view.print_header(
            repo=args.repo,
            issue=args.issue,
            router_label=args.router_url,
            memory_enabled=not args.no_memory,
        )

    try:
        result = run_pipeline(
            args.repo,
            args.issue,
            router=RouterClient(args.router_url),
            db_path=args.db,
            max_steps=args.max_steps,
            use_memory=not args.no_memory,
            on_step=view.print_step if view is not None else None,
        )
    except (ValueError, RouterError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if view is not None:
        view.print_summary(
            run_id=result.run_id,
            status=result.status,
            ship=result.ship,
            before_tests=result.before_tests,
            after_tests=result.after_tests,
            lint_passed=result.lint_passed,
            edited_files=result.edited_files,
            relevant_files=result.relevant_files,
            input_tokens=result.total_input_tokens,
            output_tokens=result.total_output_tokens,
            cost_inr=result.total_cost_inr,
            summary=result.message,
        )
        return 0 if result.ship else 1

    print(f"Run ID:        {result.run_id}")
    print(f"Status:        {result.status}")
    print(f"Reproduced:    {result.reproduced}")
    print(f"Files scouted: {', '.join(result.relevant_files) or '(none)'}")
    print(f"Files edited:  {', '.join(result.edited_files) or '(none)'}")
    print(f"Before tests:  {result.before_tests}")
    print(f"After tests:   {result.after_tests}")
    print(f"Lint passed:   {result.lint_passed}")
    print(f"Ship:          {result.ship}")
    print(
        f"Usage:         {result.total_input_tokens} in / {result.total_output_tokens} out "
        f"(₹{result.total_cost_inr:.6f})"
    )
    print(f"Summary:       {result.message}")
    return 0 if result.ship else 1


if __name__ == "__main__":
    raise SystemExit(main())
