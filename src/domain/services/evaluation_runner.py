"""
evaluation_runner.py — Orchestrates a full dataset evaluation run.

This is the central coordinator of the evaluation platform. It:
  1. Loads the dataset from the DatasetProvider
  2. Resolves the connection's dialect and schema once
  3. Creates a Langfuse dataset run trace
  4. Evaluates each item (bounded concurrency via asyncio.Semaphore)
  5. Aggregates results into a DatasetRun
  6. Writes the summary back to the TraceReporter

Every item always produces a SampleRecord and is reported, whatever fails
inside its pipeline — one bad item never aborts the run.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

import structlog

from src.domain.entities.agent_response import AgentResponse
from src.domain.entities.dataset_run import DatasetRun
from src.domain.entities.evaluation_context import EvaluationContext
from src.domain.entities.evaluation_result import EvaluationResult
from src.domain.entities.query_result import QueryResult
from src.domain.evaluators.sql_comparison_utils import (
    adapt_sqlite_benchmark_sql,
    cast_money_to_numeric,
    transpile_sql,
)
from src.domain.services.deadline import run_with_deadline
from src.domain.services.evaluation_engine import EvaluationEngine
from src.domain.services.metrics_aggregator import MetricsAggregator, SampleRecord
from src.domain.services.rate_limit import (
    QuestionScope,
    RateLimitExhaustedError,
    RateLimitPolicy,
    RateLimitStoppedError,
    RateLimitTracker,
    current_question,
    enter_question,
    is_rate_limit,
    leave_question,
    wait_before_retry,
)
from src.ports.agent_client import AgentClient
from src.ports.connection_metadata_provider import ConnectionMetadataProvider
from src.ports.dataset_provider import DatasetProvider
from src.ports.false_negative_judge import FalseNegativeJudge
from src.ports.query_executor import AgentSqlExecutor, QueryExecutor
from src.ports.trace_reporter import TraceReporter

logger = structlog.get_logger(__name__)

ProgressCallback = Callable[[int, int], None]
ItemCallback = Callable[[SampleRecord], None]

# Upper bound for reporting one sample to Langfuse (link retries included)
_REPORT_TIMEOUT_SECONDS = 180.0
# The LLM judge's result name (a second look at questions contains accuracy failed)
JUDGE_NAME = "llm_judge"


def _no_sql_reason(agent_response: AgentResponse) -> str:
    """Why an agent that finished without an error gave no SQL.

    The Deep agent says it in "verification": no_answer when it submitted no
    answer (e.g. none of its queries ran), rejected when its answer failed
    verification, and so on; "executed" false means none of its SQL ran.
    """
    meta = agent_response.metadata
    verification = meta.get("verification")
    if verification:
        reason = f"agent_gave_no_answer: {verification}"
        if meta.get("executed") is False:
            reason += " (none of the agent's SQL ran)"
        return reason
    if meta.get("is_unanswerable"):
        return "agent_found_the_question_unanswerable"
    return "agent_did_not_produce_sql"


class EvaluationRunner:
    """
    Orchestrates a dataset evaluation run end-to-end.

    Dependencies are injected — no infrastructure classes are instantiated here.
    """

    def __init__(
        self,
        dataset_provider: DatasetProvider,
        agent_client: AgentClient,
        query_executor: QueryExecutor,
        reporter: TraceReporter,
        evaluation_engine: EvaluationEngine,
        metrics_aggregator: MetricsAggregator,
        max_concurrency: int = 10,
        agent_timeout: float = 120.0,
        evaluation_timeout: float = 600.0,
        metadata_provider: ConnectionMetadataProvider | None = None,
        agent_dialect: str = "trino",
        numeric_tolerance: int = 6,
        agent_executor: AgentSqlExecutor | None = None,
        expected_on_agent_engine: bool = True,
        false_negative_judge: FalseNegativeJudge | None = None,
        judge_min_confidence: int = 80,
        rate_limit_policy: RateLimitPolicy | None = None,
    ) -> None:
        self._rate_limit_policy = rate_limit_policy or RateLimitPolicy()
        self._dataset_provider = dataset_provider
        self._agent_client = agent_client
        self._query_executor = query_executor
        self._reporter = reporter
        self._engine = evaluation_engine
        self._aggregator = metrics_aggregator
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._agent_timeout = agent_timeout
        self._evaluation_timeout = evaluation_timeout
        self._metadata_provider = metadata_provider
        self._agent_dialect = agent_dialect
        self._numeric_tolerance = numeric_tolerance
        self._agent_executor = agent_executor
        self._expected_on_agent_engine = expected_on_agent_engine
        self._false_negative_judge = false_negative_judge
        self._judge_min_confidence = judge_min_confidence

    async def run(
        self,
        dataset_name: str,
        allowed_tables: list[str],
        run_name: str | None = None,
        question_ids: list[str] | None = None,
        limit: int | None = None,
        offset: int | None = None,
        agent_kwargs: dict | None = None,
        progress_callback: ProgressCallback | None = None,
        item_callback: ItemCallback | None = None,
        rate_limits: RateLimitTracker | None = None,
        time_shift_offsets_days: list[int] | None = None,
    ) -> DatasetRun:
        """
        Execute full evaluation of a named dataset.

        Args:
            dataset_name: Langfuse dataset name.
            allowed_tables: Tables the agent is permitted to use.
            run_name: Optional label for this run (defaults to a UUID).
            question_ids: Optional list of specific item IDs to run.
            limit: Limit the number of cases to evaluate.
            offset: Offset of cases to evaluate.
            agent_kwargs: Extra agent arguments; connection_id also selects
                the connection that expected/generated SQL run against.
            progress_callback: Called with (completed, total) after each item.
            item_callback: Called with each item's SampleRecord once it is done.
            rate_limits: Lists the questions waiting out an LLM rate limit and
                lets the user stop their retries.
            time_shift_offsets_days: The time shift's offsets for this run
                (default: the configured ones).

        Returns:
            Completed DatasetRun with all metrics.
        """
        run_id = str(uuid.uuid4())
        run_name = run_name or f"eval-run-{run_id[:8]}"
        started_at = datetime.now(tz=UTC)
        agent_kwargs = agent_kwargs or {}
        connection_id = agent_kwargs.get("connection_id")

        logger.info(
            "evaluation_runner.start",
            dataset_name=dataset_name,
            run_id=run_id,
            run_name=run_name,
            allowed_tables=allowed_tables,
            connection_id=connection_id,
        )

        # ── 1. Load dataset ───────────────────────────────────────────────────
        items = await self._dataset_provider.get_dataset(dataset_name)

        # Apply filtering / subset selection
        if question_ids:
            items = [item for item in items if item.id in question_ids]
        if offset is not None:
            items = items[offset:]
        if limit is not None:
            items = items[:limit]

        logger.info("evaluation_runner.dataset_loaded", count=len(items))

        # ── 2. Connection metadata (dialect + schema), resolved once ──────────
        dialect, schema_map = await self._resolve_connection_metadata(connection_id)

        # ── 3. Create top-level trace ─────────────────────────────────────────
        trace_id = await self._reporter.create_dataset_run_trace(
            dataset_name=dataset_name,
            run_id=run_id,
            metadata={
                "run_name": run_name,
                "allowed_tables": allowed_tables,
                "item_count": len(items),
                "connection_id": connection_id,
                "connection_dialect": dialect,
            },
        )

        # ── 4. Evaluate all items (bounded concurrency) ───────────────────────
        completed = 0

        async def evaluate_and_track(item) -> SampleRecord:
            nonlocal completed
            record = await self._evaluate_item(
                item=item,
                allowed_tables=allowed_tables,
                run_id=run_id,
                run_name=run_name,
                parent_trace_id=trace_id,
                agent_kwargs=agent_kwargs,
                dialect=dialect,
                schema_map=schema_map,
                rate_limits=rate_limits,
                time_shift_offsets_days=time_shift_offsets_days,
            )
            completed += 1
            for callback, args in (
                (item_callback, (record,)),
                (progress_callback, (completed, len(items))),
            ):
                if callback is None:
                    continue
                try:
                    callback(*args)
                except Exception as exc:
                    logger.warning(
                        "evaluation_runner.progress_callback_failed", error=str(exc)
                    )
            return record

        records: list[SampleRecord] = await asyncio.gather(
            *(evaluate_and_track(item) for item in items)
        )

        # ── 5. Aggregate metrics ──────────────────────────────────────────────
        dataset_run = self._aggregator.aggregate(
            dataset_name=dataset_name,
            run_id=run_id,
            run_name=run_name,
            records=list(records),
            started_at=started_at,
            langfuse_trace_id=trace_id,
        )

        # ── 6. Write summary back ──────────────────────────────────────────────
        await self._reporter.report_run_summary(run=dataset_run, trace_id=trace_id)
        await self._reporter.flush()

        logger.info(
            "evaluation_runner.complete",
            run_id=run_id,
            total=dataset_run.total_cases,
            passed=dataset_run.passed,
            contains=dataset_run.accuracy.contains_accuracy,
            composite=dataset_run.accuracy.composite_score,
            duration_s=dataset_run.duration_seconds,
        )
        return dataset_run

    async def _resolve_connection_metadata(
        self, connection_id: int | None
    ) -> tuple[str | None, dict[str, dict[str, str]]]:
        if self._metadata_provider is None:
            return None, {}
        dialect = await self._metadata_provider.get_dialect(connection_id)
        schema_map = await self._metadata_provider.get_table_schema_map(connection_id)
        logger.info(
            "evaluation_runner.connection_metadata",
            connection_id=connection_id,
            dialect=dialect,
            tables=len(schema_map),
        )
        return dialect, schema_map

    async def _evaluate_item(
        self,
        item,
        allowed_tables: list[str],
        run_id: str,
        run_name: str,
        parent_trace_id: str,
        agent_kwargs: dict,
        dialect: str | None = None,
        schema_map: dict[str, dict[str, str]] | None = None,
        rate_limits: RateLimitTracker | None = None,
        time_shift_offsets_days: list[int] | None = None,
    ) -> SampleRecord:
        """
        Evaluate a single dataset item under the concurrency semaphore.

        Never raises: whatever fails, the item is scored with what is known
        and reported, so it always appears in the Langfuse dataset run.
        """
        async with self._semaphore:
            scope = QuestionScope(
                item_id=item.id,
                question=item.query,
                policy=self._rate_limit_policy,
                tracker=rate_limits,
            )
            token = enter_question(scope)
            try:
                return await self._evaluate_in_scope(
                    item, allowed_tables, run_id, run_name, parent_trace_id,
                    agent_kwargs, dialect, schema_map, scope, time_shift_offsets_days,
                )
            finally:
                leave_question(token)

    async def _evaluate_in_scope(
        self,
        item,
        allowed_tables: list[str],
        run_id: str,
        run_name: str,
        parent_trace_id: str,
        agent_kwargs: dict,
        dialect: str | None,
        schema_map: dict[str, dict[str, str]] | None,
        scope: QuestionScope,
        time_shift_offsets_days: list[int] | None,
    ) -> SampleRecord:
        start_ms = time.monotonic() * 1000
        context = EvaluationContext(
            dataset_item=item,
            run_id=run_id,
            query=item.query,
            expected_sql=item.expected_sql,
            allowed_tables=allowed_tables,
            connection_id=agent_kwargs.get("connection_id"),
            dialect=dialect,
            agent_dialect=self._agent_dialect,
            schema_map=schema_map or {},
            generated_on_agent_engine=bool(
                self._agent_executor
                and self._agent_executor.covers(agent_kwargs.get("connection_id"))
            ),
        )
        context.time_shift_offsets_days = time_shift_offsets_days
        self._adapt_expected_sql(context)
        context.metadata["evaluation_config"] = {
            "numeric_tolerance": self._numeric_tolerance,
            "connection_dialect": dialect,
            "agent_dialect": self._agent_dialect,
            "agent": agent_kwargs.get("agent") or "current",
            "agent_model": agent_kwargs.get("model") or "default",
            "generated_sql_engine": (
                "agent_trino" if context.generated_on_agent_engine else "connection"
            ),
        }

        results: list[EvaluationResult]
        try:
            await self._run_agent(context, agent_kwargs)
            results = await run_with_deadline(
                self._execute_and_evaluate(context),
                self._evaluation_timeout,
                label=f"evaluation of {item.id}",
            )
        except TimeoutError:
            context.timed_out = True
            context.error = context.error or (
                f"evaluation_timed_out_after_{int(self._evaluation_timeout)}s"
            )
            logger.warning("evaluation_runner.evaluation_timeout", item_id=item.id)
            results = self._error_results(context.error)
        except Exception as exc:
            context.error = context.error or f"evaluation_pipeline_error: {exc}"
            logger.error(
                "evaluation_runner.item_failed",
                item_id=item.id,
                error=str(exc),
                exc_info=True,
            )
            results = self._error_results(context.error)

        if scope.retries:
            context.metadata["rate_limit_retries"] = dict(scope.retries)
        label = scope.error_label()
        if label and context.error is None:
            # e.g. the LLM judge stayed rate limited: the question is rerun later
            context.error = label
        context.total_latency_ms = time.monotonic() * 1000 - start_ms
        try:
            await run_with_deadline(
                self._reporter.report_sample(
                    context=context,
                    results=results,
                    parent_trace_id=parent_trace_id,
                    dataset_item_id=item.id,
                    run_name=run_name,
                ),
                _REPORT_TIMEOUT_SECONDS,
                label=f"reporting of {item.id}",
            )
        except Exception as exc:
            logger.error(
                "evaluation_runner.report_sample_failed",
                item_id=item.id,
                error=str(exc),
            )
        return SampleRecord(context=context, results=results)

    @staticmethod
    def _adapt_expected_sql(context: EvaluationContext) -> None:
        """
        Benchmark gold SQL is written for its own engine (BIRD: SQLite);
        transpile it to the connection's dialect before it is executed. A
        benchmark database loaded into one schema of the connection
        ("sql_schema") also gets SQLite's case-insensitive names and LIKE,
        and, when pushed to dataverse, its tables' and columns' dataverse names
        ("sql_db_id").
        """
        metadata = context.dataset_item.metadata or {}
        source_dialect = metadata.get("sql_dialect")
        schema = metadata.get("sql_schema")
        if schema and source_dialect == "sqlite":
            transpiled = adapt_sqlite_benchmark_sql(
                context.expected_sql,
                schema,
                context.dialect or "postgres",
                db_id=metadata.get("sql_db_id"),
            )
        elif (
            not source_dialect
            or not context.dialect
            or source_dialect == context.dialect
        ):
            return
        else:
            transpiled = transpile_sql(
                context.expected_sql, read=source_dialect, write=context.dialect
            )
        if transpiled:
            context.metadata["original_expected_sql"] = context.expected_sql
            context.expected_sql = transpiled

    def _error_results(self, error: str) -> list[EvaluationResult]:
        return [
            EvaluationResult.from_error(name, error)
            for name in self._engine.evaluator_names
        ]

    async def _run_agent(self, context: EvaluationContext, agent_kwargs: dict) -> None:
        """
        Call the agent; failures are recorded on the context, never raised.

        A call the LLM provider rate limited (the agent crashed or answered
        with a 429 / rate-limit error) is retried after a wait, per the rate
        limit policy; when out of retries, or stopped by the user, the question
        is marked rate limited.
        """
        agent_start = time.monotonic() * 1000
        retry = 0
        while True:
            await self._call_agent_once(context, agent_kwargs)
            context.agent_latency_ms = time.monotonic() * 1000 - agent_start
            failed_without_sql = context.agent_crashed or (
                context.agent_response is not None and context.generated_sql is None
            )
            if not (failed_without_sql and is_rate_limit(context.error)):
                return
            retry += 1
            try:
                await wait_before_retry("agent", retry, context.error)
            except (RateLimitExhaustedError, RateLimitStoppedError):
                scope_label = self._rate_limit_label()
                context.error = scope_label or context.error
                return
            # Forget the rate-limited attempt and ask again
            context.agent_crashed = False
            context.agent_response = None
            context.generated_sql = None
            context.error = None

    @staticmethod
    def _rate_limit_label() -> str | None:
        scope = current_question()
        return scope.error_label() if scope else None

    async def _call_agent_once(self, context: EvaluationContext, agent_kwargs: dict) -> None:
        """One agent call; its outcome is recorded on the context."""
        try:
            # The agent streams keep-alive pings, so the HTTP client's read
            # timeout never fires on a stuck call: this deadline is the real limit
            agent_response = await run_with_deadline(
                self._agent_client.run(
                    query=context.query,
                    allowed_tables=context.allowed_tables,
                    **agent_kwargs,
                ),
                self._agent_timeout,
                label=f"agent call for {context.dataset_item.id}",
            )
        except TimeoutError:
            context.timed_out = True
            context.agent_call_timed_out = True
            context.error = "agent_call_timed_out"
            logger.warning(
                "evaluation_runner.agent_timeout", item_id=context.dataset_item.id
            )
            return
        except Exception as exc:
            context.agent_crashed = True
            context.error = str(exc) or type(exc).__name__
            logger.error(
                "evaluation_runner.agent_crashed",
                item_id=context.dataset_item.id,
                error=context.error,
            )
            return

        context.agent_response = agent_response
        context.generated_sql = agent_response.sql_query

        if not agent_response.succeeded:
            if agent_response.sql_query is not None:
                # Agent produced SQL but didn't complete normally (e.g. HITL escalation
                # after a Trino error). The SQL still exists and will be evaluated.
                context.error = "sql_execution_failure"
            else:
                context.error = agent_response.error or _no_sql_reason(agent_response)

        # What the agent said about its run, so a question without SQL can be
        # traced to the agent's own trace and its reason
        for key, name in (
            ("trace_id", "agent_trace_id"),
            ("verification", "agent_verification"),
            ("executed", "agent_executed"),
            ("execution_path", "agent_execution_path"),
        ):
            val = agent_response.metadata.get(key)
            if val is not None and val != []:
                context.metadata[name] = val
        if agent_response.sql_query is None and agent_response.summary:
            context.metadata["agent_summary"] = agent_response.summary[:2000]

        for key in (
            "refiner_iteration_count",
            "token_usage",
            "model_version",
            "agent_version",
            "prompt_version",
            "feature_flags",
        ):
            val = agent_response.metadata.get(key)
            if val is not None:
                context.metadata[key] = val

    async def _execute_and_evaluate(
        self, context: EvaluationContext
    ) -> list[EvaluationResult]:
        """Execute expected and generated SQL, then run every evaluator."""
        coros = []
        if context.expected_sql:
            coros.append(self._execute_expected(context))
        authorization = context.dataset_item.authorization
        if authorization is not None:
            context.metadata["authorization_principal"] = authorization.principal
            context.metadata["authorization_expectation"] = authorization.expectation
            if authorization.unrestricted_sql:
                coros.append(self._execute_unrestricted(context, authorization.unrestricted_sql))
        if context.generated_sql:
            coros.append(self._execute_generated(context))
        if coros:
            await asyncio.gather(*coros)
        await self._count_truncated_results(context)
        context.metadata.setdefault("evaluation_config", {})["expected_sql_engine"] = (
            "agent_trino" if context.expected_on_agent_engine else "connection"
        )

        if context.generated_result and context.generated_result.success:
            context.metadata["total_execution_time_ms"] = (
                context.generated_result.execution_time_ms
            )
            if context.error == "sql_execution_failure":
                # The agent didn't finish normally, but its SQL ran: a wrong
                # result is a wrong answer, not an error
                context.metadata["agent_status"] = (
                    context.agent_response.status if context.agent_response else None
                )
                context.error = None
        if context.expected_result is not None and not context.expected_result.success:
            context.metadata["expected_sql_error"] = context.expected_result.error

        results = await self._engine.run_all(context)
        await self._judge_failed_question(context, results)
        return results

    async def _judge_failed_question(
        self, context: EvaluationContext, results: list[EvaluationResult]
    ) -> None:
        """
        When contains accuracy failed the question, ask the LLM judge whether
        the generated result answers the question anyway. Its verdict is added
        as the "llm_judge" result; a confident "false negative" (confidence at
        least judge_min_confidence) turns contains accuracy into a pass, and
        the original verdict is kept in its details.
        """
        if self._false_negative_judge is None:
            return
        contains = next(
            (r for r in results if r.evaluator_name == "contains_accuracy"), None
        )
        if (
            contains is None
            or not contains.applicable
            or contains.passed
            or contains.error
        ):
            return
        generated = context.generated_result
        if (
            generated is None
            or not generated.success
            or context.expected_result is None
        ):
            results.append(
                EvaluationResult.not_applicable(JUDGE_NAME, "generated_sql_did_not_run")
            )
            return

        reason = str(contains.details.get("reason") or "results_differ")
        verdict = await self._false_negative_judge.judge(
            question=context.query,
            expected=context.expected_result,
            generated=generated,
            failure_reason=reason,
            failure_details=contains.details,
        )
        details = {
            "is_false_negative": verdict.is_false_negative,
            "confidence": verdict.confidence,
            "min_confidence": self._judge_min_confidence,
            "reasoning": verdict.reasoning,
            "key_differences": verdict.key_differences,
            "judged_failure_reason": reason,
            "model": verdict.model,
            "prompt_name": verdict.prompt_name,
            "prompt_version": verdict.prompt_version,
        }
        if verdict.error:
            results.append(
                EvaluationResult.not_applicable(
                    JUDGE_NAME, "judge_unavailable", error=verdict.error, **details
                )
            )
            return

        overturned = (
            bool(verdict.is_false_negative)
            and (verdict.confidence or 0) >= self._judge_min_confidence
        )
        details["overturned"] = overturned
        results.append(
            EvaluationResult(
                evaluator_name=JUDGE_NAME,
                score=1.0 if overturned else 0.0,
                passed=overturned,
                details=details,
            )
        )
        if overturned:
            contains.details["overturned_by_llm_judge"] = True
            contains.details["original_score"] = contains.score
            contains.score = 1.0
            contains.passed = True

    async def _execute_unrestricted(self, context: EvaluationContext, sql: str) -> None:
        """Authorization items: the same question over all the data, run with the service's own access. It is the oracle
        that tells rows the user may not see from rows that are merely wrong; it is never shown to the agent."""
        context.unrestricted_result = await self._safe_execute(sql, context.connection_id)

    async def _execute_expected(self, context: EvaluationContext) -> None:
        """
        Run the golden SQL where the agent's SQL runs, so both results come
        from the same engine; when it can't run there, run it on the
        connection. On the connection, golden SQL that treats Postgres money
        as a number (avg(money), money = integer…) is rejected by the
        database; retry it once with money columns cast to numeric.
        """
        if (
            self._expected_on_agent_engine
            and context.generated_on_agent_engine
            and await self._execute_expected_on_agent_engine(context)
        ):
            return

        sql = context.expected_sql
        result = await self._safe_execute(sql, context.connection_id)
        context.executed_expected_sql = sql
        context.expected_result = result
        if result.success or "money" not in (result.error or "").lower():
            return

        rewritten = cast_money_to_numeric(
            sql, context.schema_map, context.dialect or "postgres"
        )
        if rewritten == sql:
            return
        retry = await self._safe_execute(rewritten, context.connection_id)
        context.metadata["expected_sql_raw_error"] = result.error
        if retry.success:
            context.executed_expected_sql = rewritten
            context.expected_result = retry
            context.metadata["expected_sql_money_cast"] = True
            logger.info(
                "evaluation_runner.expected_sql_money_cast",
                item_id=context.dataset_item.id,
            )

    async def _execute_expected_on_agent_engine(
        self, context: EvaluationContext
    ) -> bool:
        """
        Run the golden SQL on the agent's engine, transpiled from the
        connection's dialect. Money columns are cast to numbers up front: that
        engine reads them as text ('$1,234.56'), which golden SQL would sort,
        compare or aggregate as strings. Returns False (reason in metadata)
        when it can't run there.
        """
        sql = context.expected_sql or ""
        if context.dialect and context.dialect != context.agent_dialect:
            sql = (
                transpile_sql(sql, read=context.dialect, write=context.agent_dialect)
                or ""
            )
        if not sql:
            context.metadata["expected_sql_agent_engine_error"] = (
                f"could not transpile the golden SQL from {context.dialect} to "
                f"{context.agent_dialect}"
            )
            return False

        candidates = [sql]
        with_numeric_money = cast_money_to_numeric(
            sql, context.schema_map, context.agent_dialect
        )
        if with_numeric_money != sql:
            candidates.insert(0, with_numeric_money)

        result = None
        for candidate in candidates:
            result = await self._safe_execute(
                candidate, context.connection_id, self._agent_executor
            )
            if result.success:
                context.executed_expected_sql = candidate
                context.expected_result = result
                context.expected_on_agent_engine = True
                if candidate is with_numeric_money:
                    context.metadata["expected_sql_money_cast"] = True
                return True

        context.metadata["expected_sql_agent_engine_error"] = (
            result.error if result else None
        )
        logger.info(
            "evaluation_runner.expected_sql_agent_engine_failed",
            item_id=context.dataset_item.id,
            error=result.error if result else None,
        )
        return False

    async def _execute_generated(self, context: EvaluationContext) -> None:
        """
        Run the agent's SQL where the agent ran it: on its own engine when that
        engine covers the connection. Otherwise run it on the connection; the
        agent writes SQL for its own engine (Trino), so when that fails on a
        connection with another dialect, retry once transpiled to that dialect.
        """
        sql = context.generated_sql or ""
        if context.generated_on_agent_engine:
            context.executed_generated_sql = sql
            context.generated_result = await self._safe_execute(
                sql, context.connection_id, self._agent_executor
            )
            return
        result = await self._safe_execute(sql, context.connection_id)
        context.executed_generated_sql = sql
        context.generated_result = result

        if (
            result.success
            or not context.dialect
            or context.dialect == context.agent_dialect
        ):
            return
        transpiled = transpile_sql(
            sql, read=context.agent_dialect, write=context.dialect
        )
        if not transpiled or transpiled.strip() == sql.strip():
            return

        retry = await self._safe_execute(transpiled, context.connection_id)
        context.metadata["generated_sql_raw_error"] = result.error
        if retry.success:
            context.executed_generated_sql = transpiled
            context.generated_result = retry
            context.metadata["generated_sql_transpiled"] = True
            logger.info(
                "evaluation_runner.generated_sql_transpiled",
                item_id=context.dataset_item.id,
                dialect=context.dialect,
            )

    async def _count_truncated_results(self, context: EvaluationContext) -> None:
        """
        When both results hit the executor's row cap their rows can't be
        compared, but their full row counts can: different counts settle
        the comparison as a mismatch.
        """
        expected, generated = context.expected_result, context.generated_result
        if not (expected and generated and expected.truncated and generated.truncated):
            return
        generated_sql = context.executed_generated_sql or context.generated_sql or ""
        exp_total, gen_total = await asyncio.gather(
            self._count_rows(
                context.executed_expected_sql or context.expected_sql,
                context.connection_id,
                self._agent_executor if context.expected_on_agent_engine else None,
            ),
            self._count_rows(
                generated_sql,
                context.connection_id,
                self._agent_executor if context.generated_on_agent_engine else None,
            ),
        )
        expected.total_row_count = exp_total
        generated.total_row_count = gen_total

    async def _count_rows(
        self, sql: str, connection_id: int | None, executor: QueryExecutor | None = None
    ) -> int | None:
        inner = sql.strip().rstrip(";")
        result = await self._safe_execute(
            f"SELECT COUNT(*) FROM ({inner}) AS __eval_count", connection_id, executor
        )
        if not result.success or not result.rows:
            return None
        try:
            return int(float(str(result.rows[0][0]).replace(",", "")))
        except (TypeError, ValueError):
            return None

    async def _safe_execute(
        self, sql: str, connection_id: int | None, executor: QueryExecutor | None = None
    ) -> QueryResult:
        try:
            return await (executor or self._query_executor).execute(
                sql, connection_id=connection_id
            )
        except Exception as exc:
            logger.error("evaluation_runner.sql_execution_error", error=str(exc))
            return QueryResult.failure(f"execution error: {exc}")
