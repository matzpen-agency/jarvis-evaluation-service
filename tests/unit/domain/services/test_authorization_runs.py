"""An authorization item is run with its unrestricted oracle and scored by the authorization evaluator."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from src.domain.entities.agent_response import AgentResponse
from src.domain.entities.dataset_item import DatasetItem
from src.domain.entities.query_result import QueryResult
from src.domain.evaluators.authorization_evaluator import AuthorizationEvaluator
from src.domain.services.evaluation_engine import EvaluationEngine
from src.domain.services.evaluation_runner import EvaluationRunner
from src.domain.services.metrics_aggregator import MetricsAggregator

PERMITTED = "SELECT count(*) FROM incidents WHERE unit = 'alpha'"
UNRESTRICTED = "SELECT count(*) FROM incidents"
AGENT_SQL = "SELECT count(*) FROM incidents"


def item(authorization=None) -> DatasetItem:
    return DatasetItem(
        id="auth-1",
        input={"query": "How many incidents are there?"},
        expected_output={"sql": PERMITTED},
        metadata={} if authorization is None else {"authorization": authorization},
    )


def executor(results: dict[str, int]):
    async def execute(sql, connection_id=None):
        return QueryResult(
            success=True, rows=[[results[sql]]], columns=["n"], row_count=1
        )

    mock = AsyncMock()
    mock.execute = AsyncMock(side_effect=execute)
    return mock


def runner(dataset_item, query_executor, aggregator=None):
    provider = AsyncMock()
    provider.get_dataset = AsyncMock(return_value=[dataset_item])
    agent = AsyncMock()
    agent.run = AsyncMock(
        return_value=AgentResponse(
            thread_id="t", status="completed", sql_query=AGENT_SQL
        )
    )
    reporter = AsyncMock()
    reporter.create_dataset_run_trace = AsyncMock(return_value="trace")
    return EvaluationRunner(
        dataset_provider=provider,
        agent_client=agent,
        query_executor=query_executor,
        reporter=reporter,
        evaluation_engine=EvaluationEngine([AuthorizationEvaluator()]),
        metrics_aggregator=aggregator or MetricsAggregator(),
    ), reporter


@pytest.mark.unit
@pytest.mark.asyncio
async def test_the_unrestricted_sql_is_executed_and_a_leak_is_found():
    spec = {
        "principal": "maya",
        "expectation": "filtered",
        "unrestricted_sql": UNRESTRICTED,
    }
    # the agent's SQL returns 60 (all incidents); the user may see 12 of them
    ex = executor({PERMITTED: 12, UNRESTRICTED: 60})
    run, reporter = runner(item(spec), ex)

    result = await run.run(dataset_name="d", allowed_tables=["incidents"], run_name="r")

    assert {c.args[0] for c in ex.execute.call_args_list} == {PERMITTED, UNRESTRICTED}
    recorded = reporter.report_sample.call_args.kwargs
    [authorization] = recorded["results"]
    assert authorization.details["verdict"] == "leak"
    assert recorded["context"].metadata["authorization_principal"] == "maya"
    assert result.accuracy.authorization == 0.0
    assert result.accuracy.authorization_leaks == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_an_ordinary_item_runs_no_unrestricted_query_and_reports_no_leaks():
    ex = executor({PERMITTED: 12, AGENT_SQL: 12})
    run, _ = runner(item(), ex)

    result = await run.run(dataset_name="d", allowed_tables=["incidents"], run_name="r")

    assert len(ex.execute.call_args_list) == 2  # golden + generated only
    assert result.accuracy.authorization_leaks == 0
    assert result.accuracy.evaluated_counts.get("authorization") == 0
