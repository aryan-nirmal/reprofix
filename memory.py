from __future__ import annotations

import json
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from storage import DEFAULT_DB_PATH

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "when",
        "where",
        "what",
        "which",
        "does",
        "not",
        "instead",
        "returns",
        "return",
        "raises",
        "raise",
        "error",
        "bug",
        "fix",
        "issue",
    }
)


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    return {t for t in tokens if len(t) >= 3 and t not in _STOPWORDS}


class FixMemory:
    """SQLite-backed memory of past runs in reprofix/app.db."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = str(db_path)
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
                CREATE TABLE IF NOT EXISTS fix_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    repo TEXT NOT NULL,
                    issue_text TEXT NOT NULL,
                    status TEXT NOT NULL,
                    relevant_files TEXT NOT NULL,
                    fix_summary TEXT NOT NULL,
                    edited_files TEXT NOT NULL,
                    before_tests TEXT NOT NULL,
                    after_tests TEXT NOT NULL,
                    cost_inr REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def save(
        self,
        *,
        run_id: str,
        repo: str,
        issue_text: str,
        status: str,
        relevant_files: list[str],
        fix_summary: str,
        edited_files: list[str],
        before_tests: str,
        after_tests: str,
        cost_inr: float,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO fix_memory (
                    run_id, repo, issue_text, status, relevant_files,
                    fix_summary, edited_files, before_tests, after_tests,
                    cost_inr, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    repo,
                    issue_text,
                    status,
                    json.dumps(relevant_files),
                    fix_summary,
                    json.dumps(edited_files),
                    before_tests,
                    after_tests,
                    cost_inr,
                    now,
                ),
            )

    def recall(
        self,
        issue_text: str,
        *,
        repo: str | None = None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Return up to `limit` past shipped fixes matching keywords or file names."""
        query_tokens = _tokenize(issue_text)
        issue_lower = issue_text.lower()
        if not query_tokens:
            return []

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, run_id, repo, issue_text, relevant_files, fix_summary, edited_files
                FROM fix_memory
                WHERE status = 'shipped'
                ORDER BY id DESC
                """
            ).fetchall()

        scored: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
        for row in rows:
            rel_files: list[str] = json.loads(row["relevant_files"])
            ed_files: list[str] = json.loads(row["edited_files"])
            past_tokens = _tokenize(row["issue_text"])
            file_tokens = {
                Path(p).stem.lower()
                for p in (*rel_files, *ed_files)
                if Path(p).stem and Path(p).stem.lower() not in _STOPWORDS
            }

            word_overlap = len(query_tokens & (past_tokens | file_tokens))
            file_mention = sum(
                2
                for p in (*rel_files, *ed_files)
                if p.lower() in issue_lower or Path(p).name.lower() in issue_lower
            )
            score = word_overlap + file_mention
            if score <= 0:
                continue

            same_repo = int(repo is not None and row["repo"] == repo)
            scored.append(
                (
                    (score, same_repo, int(row["id"])),
                    {
                        "issue_text": row["issue_text"],
                        "fix_summary": row["fix_summary"],
                        "edited_files": ed_files,
                    },
                )
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        return [entry for _, entry in scored[:limit]]


def format_recall(fixes: list[dict[str, Any]]) -> str:
    if not fixes:
        return ""
    lines = ["Past similar fixes:"]
    for item in fixes:
        edited = ", ".join(item["edited_files"]) or "(none)"
        lines.append(
            f"- Issue: {item['issue_text']} | Edited: {edited} | Fix: {item['fix_summary']}"
        )
    return "\n".join(lines)
