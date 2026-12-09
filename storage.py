from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "app.db"


class StepLogger:
    """Logs every agent-router-tool step to SQLite (reprofix/app.db)."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        on_step: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.on_step = on_step
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS step_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_num INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    agent TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    model TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    cost_inr REAL NOT NULL,
                    tool_calls TEXT NOT NULL,
                    test_result TEXT NOT NULL
                )
                """
            )

    def log_step(
        self,
        *,
        run_id: str,
        step_num: int,
        agent: str,
        prompt: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        cost_inr: float,
        tool_calls: list[dict[str, Any]],
        test_result: str,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        tool_calls_json = json.dumps(tool_calls)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO step_logs (
                    run_id, step_num, created_at, agent, prompt, model,
                    input_tokens, output_tokens, latency_ms, cost_inr,
                    tool_calls, test_result
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    step_num,
                    now,
                    agent,
                    prompt,
                    model,
                    input_tokens,
                    output_tokens,
                    latency_ms,
                    cost_inr,
                    tool_calls_json,
                    test_result,
                ),
            )
        if self.on_step is not None:
            self.on_step(
                {
                    "run_id": run_id,
                    "step_num": step_num,
                    "created_at": now,
                    "agent": agent,
                    "model": model,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "latency_ms": latency_ms,
                    "cost_inr": cost_inr,
                    "tool_calls": tool_calls,
                    "test_result": test_result,
                }
            )

    def get_run_rows(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM step_logs WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_latest_run_id(self) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT run_id FROM step_logs ORDER BY id DESC LIMIT 1").fetchone()
        return str(row["run_id"]) if row else None
