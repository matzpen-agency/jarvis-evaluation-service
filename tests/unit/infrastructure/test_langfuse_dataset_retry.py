"""Reading a Langfuse dataset waits out Langfuse's rate limit instead of failing the run."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langfuse.api.core.api_error import ApiError
from langfuse.api.resources.commons.errors.not_found_error import NotFoundError

from src.infrastructure.langfuse.langfuse_dataset_provider import (
    LangfuseDatasetProvider,
    _rate_limit_wait,
)
from src.ports.dataset_provider import DatasetNotFoundError

RATE_LIMITED_BODY = {
    "message": "Rate limit exceeded",
    "code": "rate_limited",
    "details": {
        "retryAfterSeconds": 46,
        "limit": 100,
        "remaining": 0,
        "resetAt": "2026-12-02T14:04:10.117Z",
    },
}


def _rate_limited() -> ApiError:
    """What the Langfuse SDK raises on a 429."""
    return ApiError(status_code=429, body=RATE_LIMITED_BODY)


def _provider(*answers):
    client = MagicMock()
    client.get_dataset.side_effect = list(answers)
    return LangfuseDatasetProvider(client=client, parser=MagicMock()), client


def test_rate_limit_wait_reads_retry_after():
    assert _rate_limit_wait(_rate_limited()) == 47.0
    assert _rate_limit_wait(ApiError(status_code=429, body=None)) == 30.0
    assert _rate_limit_wait(ApiError(status_code=429, body={"retryAfterSeconds": 600})) == 90.0
    # an error without a status code: only the words count, never digits
    assert _rate_limit_wait(Exception("Rate limit exceeded, retryAfterSeconds: 5")) == 6.0
    assert _rate_limit_wait(Exception("connection reset")) is None


@pytest.mark.parametrize(
    "error",
    [
        Exception("ReadTimeout (request_id=7f1429ab)"),  # "429" inside an id
        ApiError(status_code=500, body={"message": "took 4290 ms"}),
    ],
)
def test_digits_in_the_text_are_not_a_rate_limit(error):
    assert _rate_limit_wait(error) is None


@pytest.mark.asyncio
async def test_waits_out_a_rate_limit_then_loads_the_dataset():
    dataset = SimpleNamespace(items=[])
    provider, client = _provider(_rate_limited(), _rate_limited(), dataset)
    with patch("asyncio.sleep", new=AsyncMock()) as sleep:
        assert await provider.get_dataset("text2sql_connection_1659") == []
    assert [c.args[0] for c in sleep.await_args_list] == [47.0, 47.0]
    assert client.get_dataset.call_count == 3


@pytest.mark.asyncio
async def test_gives_up_after_five_rate_limits():
    provider, client = _provider(*[_rate_limited() for _ in range(6)])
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
    provider, client = _provider(NotFoundError({"message": "Dataset not found"}))
    with pytest.raises(DatasetNotFoundError):
        await provider.get_dataset("x")
    assert client.get_dataset.call_count == 1


@pytest.mark.asyncio
async def test_digits_in_a_timeout_are_not_a_missing_dataset():
    """An error that only contains "404" (here in a duration) is retried, not "not found"."""
    dataset = SimpleNamespace(items=[])
    provider, client = _provider(Exception("ReadTimeout after 4040 ms"), dataset)
    with patch("asyncio.sleep", new=AsyncMock()) as sleep:
        assert await provider.get_dataset("x") == []
    assert client.get_dataset.call_count == 2
    assert [c.args[0] for c in sleep.await_args_list] == [2.0]


@pytest.mark.asyncio
async def test_a_rate_limit_body_with_404_in_it_is_still_a_rate_limit():
    body = {**RATE_LIMITED_BODY, "details": {**RATE_LIMITED_BODY["details"], "resetAt": "2026-12-02T14:04:04.404Z"}}
    dataset = SimpleNamespace(items=[])
    provider, _ = _provider(ApiError(status_code=429, body=body), dataset)
    with patch("asyncio.sleep", new=AsyncMock()) as sleep:
        assert await provider.get_dataset("x") == []
    assert [c.args[0] for c in sleep.await_args_list] == [47.0]
