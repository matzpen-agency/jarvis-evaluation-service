"""
langfuse_dataset_provider.py — Langfuse implementation of DatasetProvider.

Loads dataset items from Langfuse and maps them to the generic DatasetItem
domain entity using the configurable DatasetItemParser.

Benchmark datasets (e.g. "bird-<db_id>") come from the configured
BenchmarkProvider instead and are upserted into Langfuse, so evaluation runs
can be linked to them.
"""

from __future__ import annotations

import asyncio
import re

import langfuse as lf_sdk
import structlog

from src.domain.entities.dataset_item import DatasetItem
from src.ports.benchmark_provider import BenchmarkProvider
from src.ports.dataset_item_parser import DatasetItemParser
from src.ports.dataset_provider import DatasetNotFoundError, DatasetProvider

logger = structlog.get_logger(__name__)

__all__ = ["DatasetNotFoundError", "LangfuseDatasetProvider"]

# Langfuse allows 100 API calls a minute. When a run's questions were just
# synced into it, that minute's budget can be spent: Langfuse then answers 429
# with how long to wait (retryAfterSeconds). Wait that long, a few times,
# instead of failing the run after a few seconds.
_GET_DATASET_ATTEMPTS = 3
_RATE_LIMIT_ATTEMPTS = 5
_RATE_LIMIT_MAX_WAIT = 90.0
_RETRY_AFTER = re.compile(r"retryafterseconds\W+(\d+(?:\.\d+)?)", re.IGNORECASE)


def _status(exc: BaseException) -> int | None:
    """The HTTP status of a Langfuse API error (the SDK's ApiError carries it), else None."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def _retry_after(exc: BaseException) -> float | None:
    """retryAfterSeconds from the error's body (top level or under "details"), else from its text."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        for where in (body, body.get("details")):
            value = where.get("retryAfterSeconds") if isinstance(where, dict) else None
            if isinstance(value, int | float):
                return float(value)
    match = _RETRY_AFTER.search(str(exc))
    return float(match.group(1)) if match else None


def _rate_limit_wait(exc: BaseException) -> float | None:
    """
    Seconds to wait when Langfuse rate limited the call (HTTP 429), else None.

    Decided by the error's status code, not by digits in its text: a timeout
    whose request id holds "1429" isn't a rate limit. Only an error without a
    status code falls back to its text ("rate limit").
    """
    status = _status(exc)
    if status is not None:
        if status != 429:
            return None
    elif "rate limit" not in str(exc).lower():
        return None
    after = _retry_after(exc)
    wait = after + 1.0 if after is not None else 30.0
    return min(wait, _RATE_LIMIT_MAX_WAIT)


def _dataset_missing(exc: BaseException) -> bool:
    """Langfuse answered 404 (by status code; "not found" in the text only without one)."""
    status = _status(exc)
    if status is not None:
        return status == 404
    return "not found" in str(exc).lower()


class LangfuseDatasetProvider(DatasetProvider):
    """
    Retrieves dataset items from Langfuse and maps them via a parser.

    Gracefully handles Langfuse connectivity issues by raising
    DatasetNotFoundError so the API layer can return a clear 404.
    """

    def __init__(
        self,
        client: lf_sdk.Langfuse,
        parser: DatasetItemParser,
        benchmark: BenchmarkProvider | None = None,
    ) -> None:
        self._client = client
        self._parser = parser
        self._benchmark = benchmark

    async def get_dataset(self, name: str) -> list[DatasetItem]:
        """
        Load all items from a named Langfuse dataset.

        Raises:
            DatasetNotFoundError: If the dataset does not exist.
        """
        logger.info("langfuse_dataset_provider.loading", dataset_name=name)
        if self._benchmark is not None and self._benchmark.owns(name):
            items = await self._benchmark.load(name)
            await asyncio.to_thread(
                self._sync_to_langfuse, name, items, self._benchmark.description(name)
            )
            return items

        dataset = None
        failures = rate_limited = 0
        while dataset is None:
            try:
                # Sync SDK call (paginated HTTP) — keep it off the event loop
                dataset = await asyncio.to_thread(self._client.get_dataset, name)
            except Exception as exc:
                wait = _rate_limit_wait(exc)
                is_rate_limited = wait is not None
                if not is_rate_limited and _dataset_missing(exc):
                    raise DatasetNotFoundError(
                        f"Dataset '{name}' not found in Langfuse."
                    ) from exc
                if is_rate_limited:
                    rate_limited += 1
                    if rate_limited >= _RATE_LIMIT_ATTEMPTS:
                        raise
                else:
                    failures += 1
                    if failures >= _GET_DATASET_ATTEMPTS:
                        raise
                    wait = 2.0 * failures
                logger.warning(
                    "langfuse_dataset_provider.get_dataset_retry",
                    attempt=failures + rate_limited,
                    rate_limited=is_rate_limited,
                    wait_seconds=wait,
                    error=str(exc),
                )
                await asyncio.sleep(wait)

        items: list[DatasetItem] = []
        for raw_item in dataset.items:
            try:
                raw_dict = {
                    "id": raw_item.id,
                    "input": raw_item.input or {},
                    "expected_output": raw_item.expected_output or {},
                    "metadata": raw_item.metadata or {},
                }
                parsed = self._parser.parse(raw_dict)
                items.append(parsed)
            except Exception as exc:
                logger.warning(
                    "langfuse_dataset_provider.item_parse_failed",
                    item_id=getattr(raw_item, "id", "unknown"),
                    error=str(exc),
                )

        logger.info(
            "langfuse_dataset_provider.loaded",
            dataset_name=name,
            total_items=len(items),
        )
        return items

    def _sync_to_langfuse(
        self, dataset_name: str, items: list[DatasetItem], description: str
    ) -> None:
        """
        Upsert locally built dataset items into Langfuse under their own IDs so
        that the run's dataset-run-item links resolve (otherwise linking fails
        with 404 and the experiment shows no items).
        """
        if self._client is None:
            return
        try:
            self._client.create_dataset(name=dataset_name, description=description)
        except Exception:
            pass  # already exists

        synced = 0
        for item in items:
            try:
                self._client.create_dataset_item(
                    dataset_name=dataset_name,
                    id=item.id,
                    input=item.input,
                    expected_output=item.expected_output,
                    metadata=item.metadata,
                )
                synced += 1
            except Exception as exc:
                logger.warning(
                    "langfuse_dataset_provider.sync_item_failed",
                    item_id=item.id,
                    error=str(exc),
                )
        logger.info(
            "langfuse_dataset_provider.synced_to_langfuse",
            dataset_name=dataset_name,
            synced=synced,
            total=len(items),
        )
