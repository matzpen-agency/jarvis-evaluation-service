"""Reading a Langfuse dataset waits out Langfuse's rate limit instead of failing the run."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.infrastructure.langfuse.langfuse_dataset_provider import (
    LangfuseDatasetProvider,
    _rate_limit_wait,
)
from src.ports.dataset_provider import DatasetNotFoundError

RATE_LIMITED = (
    "status_code: 429, body: {'message': 'Rate limit exceeded', 'code': 'rate_limited', "
    "'details': {'retryAfterSeconds': 46, 'limit': 100, 'remaining': 0, "
    "'resetAt': '2026-12-02T14:04:10.117Z'}}"
)


def _provider(*answers):
    client = MagicMock()
    client.get_dataset.side_effect = list(answers)
    return LangfuseDatasetProvider(client=client, parser=MagicMock()), client


def test_rate_limit_wait_reads_retry_after():
    assert _rate_limit_wait(RATE_LIMITED.lower()) == 47.0
    assert _rate_limit_wait("status_code: 429") == 30.0
    assert _rate_limit_wait("retryafterseconds: 600, 429") == 90.0
    assert _rate_limit_wait("connection reset") is None


@pytest.mark.asyncio
async def test_waits_out_a_rate_limit_then_loads_the_dataset():
    dataset = SimpleNamespace(items=[])
    provider, client = _provider(Exception(RATE_LIMITED), Exception(RATE_LIMITED), dataset)
    with patch("asyncio.sleep", new=AsyncMock()) as sleep:
        assert await provider.get_dataset("text2sql_connection_1659") == []
    assert [c.args[0] for c in sleep.await_args_list] == [47.0, 47.0]
    assert client.get_dataset.call_count == 3


@pytest.mark.asyncio
async def test_gives_up_after_five_rate_limits():
    provider, client = _provider(*[Exception(RATE_LIMITED)] * 6)
    with patch("asyncio.sleep", new=AsyncMock()), pytest.raises(Exception, match="429"):
        await provider.get_dataset("text2sql_connection_1659")
    assert client.get_dataset.call_count == 5


@pytest.mark.asyncio
async def test_other_errors_still_retry_three_times():
    provider, client = _provider(*[Exception("connection reset")] * 4)
    with patch("asyncio.sleep", new=AsyncMock()) as sleep, pytest.raises(Exception, match="reset"):
        await provider.get_dataset("x")
    assert client.get_dataset.call_count == 3
    assert [c.args[0] for c in sleep.await_args_list] == [2.0, 4.0]


@pytest.mark.asyncio
async def test_a_missing_dataset_is_not_retried():
    provider, client = _provider(Exception("404 not found"))
    with pytest.raises(DatasetNotFoundError):
        await provider.get_dataset("x")
    assert client.get_dataset.call_count == 1
