"""
bird_minidev_loader.py — BIRD Mini-Dev 2026, the public benchmark the studio runs.

Source: birdsql/bird_mini_dev (2026 bundle), its questions translated to Hebrew
with corrected gold SQL: 11 databases, 76 tables. Each database is loaded into
the BIRD connection's database as one schema, "bird_<db_id>", with clean
column names (see bird_questions/commands.txt); on dev161 that is the Trino
catalog "bird".

The gold SQL is Trino, already qualified as "bird_<db_id>"."<table>", and the
file keeps only questions whose gold SQL returned BIRD's SQLite answer when
run there. A connection in another dialect gets it transpiled by the runner.

Datasets: "bird-all" is every question; "bird-<db_id>" one database's.
"""

from __future__ import annotations

import json
from functools import cached_property

import structlog

from src.domain.entities.dataset_item import DatasetItem

logger = structlog.get_logger(__name__)

MINIDEV_SOURCE = "bird-minidev-2026"
MINIDEV_SQL_DIALECT = "trino"


class BirdMiniDevLoader:
    """Reads the bundled BIRD Mini-Dev JSONL and builds DatasetItems."""

    label = "BIRD Mini-Dev"

    def __init__(self, path: str, include_evidence: bool = True) -> None:
        self._path = path
        self._include_evidence = include_evidence

    def db_ids(self) -> list[str]:
        return sorted({row["db_id"] for row in self._rows})

    def bundled_db_ids(self) -> list[str]:
        """Every Mini-Dev database is loaded on the BIRD connection."""
        return self.db_ids()

    def load(self, db_id: str) -> list[DatasetItem]:
        return [self._to_item(row) for row in self._rows if row["db_id"] == db_id]

    def load_bundled(self) -> list[DatasetItem]:
        return [self._to_item(row) for row in self._rows]

    @cached_property
    def _rows(self) -> list[dict]:
        try:
            with open(self._path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"BIRD Mini-Dev questions file not found at {self._path} (BIRD_MINIDEV_PATH)"
            ) from exc
        logger.info("bird_minidev_loader.loaded", path=self._path, questions=len(rows))
        return rows

    def _to_item(self, row: dict) -> DatasetItem:
        question = (row.get("question") or "").strip()
        evidence = (row.get("evidence") or "").strip()
        # The same text as the connection's Prompt-tab tests in Jeen
        query = f"{question}\n{evidence}" if self._include_evidence and evidence else question
        return DatasetItem(
            id=f"bird-minidev-{row['question_id']}",
            input={"query": query},
            expected_output={"sql": (row.get("SQL") or "").strip()},
            metadata={
                "source": MINIDEV_SOURCE,
                "db_id": row["db_id"],
                "bird_question_id": row["question_id"],
                "difficulty": row.get("difficulty") or "",
                "evidence": evidence,
                "sql_dialect": MINIDEV_SQL_DIALECT,
            },
        )
