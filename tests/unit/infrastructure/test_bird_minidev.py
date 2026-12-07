"""
test_bird_minidev.py — BIRD Mini-Dev, the public benchmark "Run Public
Benchmark" evaluates: loading, the dataset a BIRD connection resolves to, and
its Trino gold SQL on Trino and other dialects.
"""

from __future__ import annotations

import json
import socket

import pytest

from src.domain.entities.evaluation_context import EvaluationContext
from src.domain.services.evaluation_runner import EvaluationRunner
from src.infrastructure.bird.bird_benchmark_provider import BirdBenchmarkProvider
from src.infrastructure.bird.bird_minidev_loader import BirdMiniDevLoader
from src.ports.dataset_provider import DatasetNotFoundError

ROWS = [
    {
        "question_id": 1,
        "db_id": "financial",
        "difficulty": "simple",
        "question": "כמה חשבונות יש?",
        "evidence": "חשבון הוא שורה בטבלת account",
        "SQL": 'SELECT COUNT(*) AS col_0 FROM "bird_financial"."account"',
    },
    {
        "question_id": 2,
        "db_id": "financial",
        "difficulty": "challenging",
        "question": "כמה לקוחות?",
        "evidence": "",
        "SQL": 'SELECT COUNT(*) AS col_0 FROM "bird_financial"."client"',
    },
    {
        "question_id": 3,
        "db_id": "superhero",
        "difficulty": "moderate",
        "question": "כמה גיבורים?",
        "evidence": None,
        "SQL": 'SELECT COUNT(*) AS col_0 FROM "bird_superhero"."superhero"',
    },
]


@pytest.fixture
def loader(tmp_path) -> BirdMiniDevLoader:
    path = tmp_path / "minidev.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS))
    return BirdMiniDevLoader(path=str(path))


@pytest.mark.unit
def test_items_carry_question_hint_and_trino_gold(loader):
    items = loader.load("financial")
    assert [i.id for i in items] == ["bird-minidev-1", "bird-minidev-2"]
    first = items[0]
    assert first.input["query"] == "כמה חשבונות יש?\nחשבון הוא שורה בטבלת account"
    assert items[1].input["query"] == "כמה לקוחות?"
    assert first.expected_output["sql"] == ROWS[0]["SQL"]
    assert first.metadata["sql_dialect"] == "trino"
    assert first.metadata["db_id"] == "financial"
    assert first.metadata["difficulty"] == "simple"
    assert "sql_schema" not in first.metadata


@pytest.mark.unit
def test_hint_can_be_left_out(tmp_path):
    path = tmp_path / "minidev.jsonl"
    path.write_text(json.dumps(ROWS[0], ensure_ascii=False))
    item = BirdMiniDevLoader(path=str(path), include_evidence=False).load_bundled()[0]
    assert item.input["query"] == "כמה חשבונות יש?"


@pytest.mark.unit
@pytest.mark.parametrize("connection", ["bird", "bird_trino", "BIRD Mini-Dev"])
def test_a_bird_connection_runs_every_minidev_question(loader, connection):
    provider = BirdBenchmarkProvider(loader)
    assert provider.dataset_for_connection(connection) == "bird-all"


@pytest.mark.unit
async def test_bird_all_loads_every_question(loader):
    provider = BirdBenchmarkProvider(loader)
    items = await provider.load("bird-all")
    assert len(items) == 3
    assert "BIRD Mini-Dev" in provider.description("bird-all")
    assert "financial, superhero" in provider.description("bird-all")


@pytest.mark.unit
async def test_one_database_by_connection_name(loader):
    provider = BirdBenchmarkProvider(loader)
    assert provider.dataset_for_connection("bird_superhero") == "bird-superhero"
    assert [i.id for i in await provider.load("bird-superhero")] == ["bird-minidev-3"]


@pytest.mark.unit
async def test_unknown_database_is_a_clear_error(loader):
    provider = BirdBenchmarkProvider(loader)
    with pytest.raises(DatasetNotFoundError, match="financial, superhero"):
        await provider.load("bird-books")
    with pytest.raises(DatasetNotFoundError, match="financial, superhero"):
        provider.dataset_for_connection("AdventureWorksDW")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("dialect", "transpiled"), [("trino", False), (None, False), ("postgres", True)]
)
def test_runner_keeps_trino_gold_on_trino(loader, dialect, transpiled):
    item = loader.load("financial")[0]
    context = EvaluationContext(
        dataset_item=item,
        run_id="r",
        query=item.input["query"],
        expected_sql=item.expected_output["sql"],
        allowed_tables=[],
        dialect=dialect,
    )
    EvaluationRunner._adapt_expected_sql(context)
    assert ("original_expected_sql" in context.metadata) is transpiled
    assert '"bird_financial"' in context.expected_sql


@pytest.mark.unit
def test_bundled_minidev_loads_without_network(monkeypatch):
    """Private-network deployments: the default benchmark is the bundled Mini-Dev."""
    from src.api.dependencies.container import _get_benchmark_provider, get_settings

    def no_network(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.delenv("BIRD_MINIDEV_PATH", raising=False)
    get_settings.cache_clear()
    _get_benchmark_provider.cache_clear()

    bird = _get_benchmark_provider()._loader
    assert isinstance(bird, BirdMiniDevLoader)
    assert bird.db_ids() == [
        "california_schools",
        "card_games",
        "codebase_community",
        "debit_card_specializing",
        "european_football_2",
        "financial",
        "formula_1",
        "student_club",
        "superhero",
        "thrombosis_prediction",
        "toxicology",
    ]
    items = bird.load_bundled()
    assert len(items) == MINIDEV_QUESTIONS
    assert len({i.id for i in items}) == len(items)
    assert all(i.expected_sql and i.input["query"] for i in items)
    assert all('"bird_' in i.expected_sql for i in items)
    get_settings.cache_clear()
    _get_benchmark_provider.cache_clear()


# Questions in src/config/bird/bird_minidev_2026_he.jsonl (of 493)
MINIDEV_QUESTIONS = 492
