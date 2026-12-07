"""
container.py — Dependency injection container.

Wires all abstractions (ports) to their concrete implementations (infrastructure).
FastAPI's Depends() system is used throughout — no service locator pattern.

The API layer never imports infrastructure classes directly.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Annotated, Any

import langfuse as lf_sdk
import trino
import trino.auth
from fastapi import Depends

from src.application.use_cases.run_dataset_evaluation_use_case import (
    BackendTableResolver,
    RunDatasetEvaluationUseCase,
)
from src.application.use_cases.run_mcp_dataset_evaluation_use_case import (
    RunMcpDatasetEvaluationUseCase,
)
from src.config.settings import Settings
from src.domain.evaluators.component_match_evaluator import ComponentMatchEvaluator
from src.domain.evaluators.contains_evaluator import ContainsEvaluator
from src.domain.evaluators.dialect_validity_evaluator import DialectValidityEvaluator
from src.domain.evaluators.execution_accuracy_evaluator import (
    ExecutionAccuracyEvaluator,
)
from src.domain.evaluators.schema_validity_evaluator import (
    SchemaValidityEvaluator,
)
from src.domain.evaluators.sql_exact_match_evaluator import SqlExactMatchEvaluator
from src.domain.evaluators.time_shift_evaluator import TimeShiftEvaluator
from src.domain.metrics.composite_score_calculator import CompositeWeights
from src.domain.services.evaluation_engine import EvaluationEngine
from src.domain.services.evaluation_runner import EvaluationRunner
from src.domain.services.metrics_aggregator import MetricsAggregator
from src.domain.services.rate_limit import (
    RateLimitPolicy,
    configure as configure_rate_limits,
)
from src.infrastructure.bird.bird_benchmark_provider import BirdBenchmarkProvider
from src.infrastructure.bird.bird_dataset_loader import BirdDatasetLoader
from src.infrastructure.bird.bird_minidev_loader import BirdMiniDevLoader
from src.infrastructure.jeen.jeen_metadata_client import (
    JeenConnectionMetadataProvider,
    JeenMetadataClient,
    JeenQueryExecutor,
)
from src.infrastructure.langfuse.langfuse_client_factory import create_langfuse_client
from src.infrastructure.langfuse.langfuse_dataset_provider import (
    LangfuseDatasetProvider,
)
from src.infrastructure.langfuse.langfuse_reporter import LangfuseReporter
from src.infrastructure.langfuse.text_to_sql_dataset_item_parser import (
    TextToSqlDatasetItemParser,
)
from src.infrastructure.llm.llm_false_negative_judge import LlmFalseNegativeJudge
from src.infrastructure.llm.llm_order_judge import LlmOrderJudge
from src.infrastructure.text_to_sql_agent.agent_router import (
    CURRENT_AGENT,
    DEEP_AGENT,
    PREVIOUS_AGENT,
    AgentRouter,
)
from src.infrastructure.text_to_sql_agent.mcp_agent_client import McpAgentClient
from src.infrastructure.text_to_sql_agent.previous_agent_client import (
    PreviousAgentClient,
)
from src.infrastructure.text_to_sql_agent.text_to_sql_agent_client import (
    TextToSqlAgentClient,
)
from src.infrastructure.trino.agent_trino_query_executor import (
    AgentTrinoQueryExecutor,
    parse_catalog_map,
)
from src.infrastructure.trino.trino_query_executor import TrinoQueryExecutor
from src.ports.benchmark_provider import BenchmarkProvider
from src.ports.connection_metadata_provider import ConnectionMetadataProvider
from src.ports.false_negative_judge import FalseNegativeJudge
from src.ports.order_judge import OrderJudge
from src.ports.query_executor import AgentSqlExecutor, QueryExecutor


@lru_cache
def get_settings() -> Settings:
    """Return the singleton Settings instance."""
    return Settings()



def rate_limit_policy(settings: Settings) -> RateLimitPolicy:
    """How LLM calls wait out the provider's rate limit (also calls outside a question)."""
    policy = RateLimitPolicy(
        max_retries=settings.LLM_RATE_LIMIT_MAX_RETRIES,
        wait_seconds=settings.LLM_RATE_LIMIT_RETRY_WAIT_SECONDS,
    )
    configure_rate_limits(policy)
    return policy

# ── Infrastructure factories ───────────────────────────────────────────────────


@lru_cache
def _get_cached_langfuse_client():
    """Create and return the Langfuse SDK client (None if unconfigured) (Cached)."""
    return create_langfuse_client(get_settings())


def get_langfuse_client() -> lf_sdk.Langfuse | None:
    """Dependency provider for Langfuse SDK client."""
    return _get_cached_langfuse_client()


@lru_cache
def _get_benchmark_provider() -> BenchmarkProvider:
    """The public benchmark offered as dataset "<benchmark name>" (BIRD).
    To use another benchmark, return its BenchmarkProvider adapter here."""
    settings = get_settings()
    if settings.BIRD_MINIDEV_PATH:
        return BirdBenchmarkProvider(
            BirdMiniDevLoader(
                path=_project_path(settings.BIRD_MINIDEV_PATH),
                include_evidence=settings.BIRD_INCLUDE_EVIDENCE,
            )
        )
    return BirdBenchmarkProvider(
        BirdDatasetLoader(
            path=_project_path(settings.BIRD_DATASET_PATH),
            include_evidence=settings.BIRD_INCLUDE_EVIDENCE,
            databases_dir=_project_path(settings.BIRD_DATABASES_DIR),
            schema_prefix=settings.BIRD_SCHEMA_PREFIX,
            dataverse_schema=settings.BIRD_DATAVERSE_SCHEMA,
        )
    )


def _project_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    project_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    )
    return os.path.join(project_root, path)


@lru_cache
def _get_order_judge() -> OrderJudge | None:
    """LLM order judge shared across requests (it caches decisions), or None
    when disabled or no LLM key is configured."""
    settings = get_settings()
    api_key = settings.llm_api_key
    if not settings.ORDER_JUDGE_ENABLED or not api_key:
        return None
    return LlmOrderJudge(
        base_url=settings.LLM_BASE_URL,
        api_key=api_key,
        model=settings.LLM_MODEL,
        timeout=settings.LLM_TIMEOUT,
        cache_path=_project_path(settings.ORDER_JUDGE_CACHE_PATH),
    )


@lru_cache
def _get_false_negative_judge() -> FalseNegativeJudge | None:
    """The LLM judge for failed questions, or None when LLM_JUDGE_PROMPT_NAME,
    an LLM key or Langfuse (where the prompt lives) is missing."""
    settings = get_settings()
    api_key = settings.llm_api_key
    if not settings.LLM_JUDGE_PROMPT_NAME or not api_key:
        return None
    langfuse_client = _get_cached_langfuse_client()
    if langfuse_client is None:
        return None
    return LlmFalseNegativeJudge(
        langfuse_client=langfuse_client,
        prompt_name=settings.LLM_JUDGE_PROMPT_NAME,
        base_url=settings.LLM_BASE_URL,
        api_key=api_key,
        model=settings.LLM_JUDGE_MODEL or settings.LLM_MODEL,
        timeout=settings.LLM_JUDGE_TIMEOUT,
    )


def _verify_value(value: bool | str) -> bool | str:
    if isinstance(value, str):
        if value.lower() in ("false", "0", "no", "off"):
            return False
        if value.lower() in ("true", "1", "yes", "on"):
            return True
    return value


@lru_cache
def _get_agent_executor() -> AgentSqlExecutor | None:
    """Executor for SQL on the agent's own Trino, or None when it isn't
    configured (no host, or neither a default catalog nor per-connection ones)."""
    settings = get_settings()
    catalogs = parse_catalog_map(settings.AGENT_TRINO_CATALOGS)
    if not (catalogs or settings.AGENT_TRINO_CATALOG) or not settings.AGENT_TRINO_HOST:
        return None

    def _connection_factory(catalog: str):
        auth = None
        if settings.AGENT_TRINO_CERT_PATH and settings.AGENT_TRINO_KEY_PATH:
            auth = trino.auth.CertificateAuthentication(
                settings.AGENT_TRINO_CERT_PATH, settings.AGENT_TRINO_KEY_PATH
            )
        return trino.dbapi.connect(
            host=settings.AGENT_TRINO_HOST,
            port=settings.AGENT_TRINO_PORT,
            user=settings.AGENT_TRINO_USER,
            catalog=catalog,
            schema=settings.AGENT_TRINO_SCHEMA,
            http_scheme=settings.AGENT_TRINO_HTTP_SCHEME,
            request_timeout=settings.AGENT_TRINO_REQUEST_TIMEOUT,
            verify=_verify_value(settings.AGENT_TRINO_VERIFY),
            auth=auth,
        )

    return AgentTrinoQueryExecutor(
        connection_factory=_connection_factory,
        catalogs=catalogs,
        max_rows=settings.AGENT_TRINO_MAX_ROWS,
        default_catalog=settings.AGENT_TRINO_CATALOG,
        max_concurrent_queries=settings.AGENT_TRINO_MAX_CONCURRENT_QUERIES,
    )


@lru_cache
def _get_cached_jeen_client() -> JeenMetadataClient | None:
    """Jeen metadata client shared across requests (it caches schema), or None."""
    settings = get_settings()
    api_key = settings.JEEN_METADATA_MCP_KEY.get_secret_value()
    if not api_key or not settings.JEEN_METADATA_MCP_URL:
        return None
    return JeenMetadataClient(
        url=settings.JEEN_METADATA_MCP_URL,
        api_key=api_key,
        timeout=settings.JEEN_METADATA_TIMEOUT,
        max_rows=settings.JEEN_RUN_QUERY_MAX_ROWS,
        max_concurrency=settings.JEEN_MAX_CONCURRENT_QUERIES,
    )


def get_query_executor(
    settings: Annotated[Settings, Depends(get_settings)],
) -> QueryExecutor:
    """
    Executor for expected/generated SQL: Jeen run_query on the item's
    connection when Jeen is configured (direct Trino when no connection_id),
    otherwise direct Trino.
    """
    trino_executor = _get_trino_query_executor(settings)
    jeen_client = _get_cached_jeen_client()
    if jeen_client is None:
        return trino_executor
    return JeenQueryExecutor(jeen_client, fallback=trino_executor)


def _get_trino_query_executor(settings: Settings) -> QueryExecutor:
    """Create and return a direct Trino query executor."""

    def _connection_factory():
        verify_val = settings.TRINO_VERIFY
        if isinstance(verify_val, str):
            if verify_val.lower() in ("false", "0", "no", "off"):
                verify_val = False
            elif verify_val.lower() in ("true", "1", "yes", "on"):
                verify_val = True

        kwargs: dict = {
            "host": settings.TRINO_HOST,
            "port": settings.TRINO_PORT,
            "user": settings.TRINO_USER,
            "catalog": settings.TRINO_CATALOG,
            "schema": settings.TRINO_SCHEMA,
            "http_scheme": settings.TRINO_HTTP_SCHEME,
            "request_timeout": settings.TRINO_REQUEST_TIMEOUT,
            "verify": verify_val,
        }
        trino_password = settings.TRINO_PASSWORD.get_secret_value()
        if trino_password:
            kwargs["auth"] = trino.auth.BasicAuthentication(
                settings.TRINO_USER, trino_password
            )
        if settings.TRINO_CERT_PATH and settings.TRINO_KEY_PATH:
            kwargs["auth"] = trino.auth.CertificateAuthentication(
                settings.TRINO_CERT_PATH, settings.TRINO_KEY_PATH
            )
        return trino.dbapi.connect(**kwargs)

    return TrinoQueryExecutor(
        connection_factory=_connection_factory,
        enabled=settings.TRINO_ENABLED,
    )


def get_backend_table_resolver(
    settings: Annotated[Settings, Depends(get_settings)],
) -> BackendTableResolver:
    """Create and return the backend table resolver."""
    return BackendTableResolver(
        backend_url=settings.BACKEND_URL,
        timeout=settings.BACKEND_TIMEOUT,
    )


def get_connection_metadata_provider(
    resolver: Annotated[BackendTableResolver, Depends(get_backend_table_resolver)],
) -> ConnectionMetadataProvider:
    """Connection dialect/schema from Jeen when configured, else the backend tables."""
    jeen_client = _get_cached_jeen_client()
    if jeen_client is None:
        return resolver
    return JeenConnectionMetadataProvider(jeen_client)


# ── Domain service factories ───────────────────────────────────────────────────


def get_evaluation_engine(
    settings: Annotated[Settings, Depends(get_settings)],
    query_executor: Annotated[QueryExecutor, Depends(get_query_executor)],
    table_resolver: Annotated[
        ConnectionMetadataProvider, Depends(get_connection_metadata_provider)
    ],
) -> EvaluationEngine:
    """
    Build the EvaluationEngine with all registered evaluator plugins.

    To add a new evaluator: instantiate it here and append to the list.
    No other code changes are required.
    """
    evaluators = [
        ExecutionAccuracyEvaluator(
            numeric_tolerance=settings.NUMERIC_COMPARISON_TOLERANCE,
            order_judge=_get_order_judge(),
        ),
        ContainsEvaluator(
            numeric_tolerance=settings.NUMERIC_COMPARISON_TOLERANCE,
            order_judge=_get_order_judge(),
        ),
        SqlExactMatchEvaluator(),
        TimeShiftEvaluator(
            query_executor=query_executor,
            offsets_days=settings.TIME_SHIFT_OFFSETS_DAYS,
            numeric_tolerance=settings.NUMERIC_COMPARISON_TOLERANCE,
            table_resolver=table_resolver,
            shift_timeout_seconds=settings.TIME_SHIFT_TIMEOUT,
            order_judge=_get_order_judge(),
            agent_executor=_get_agent_executor(),
            false_negative_judge=_get_false_negative_judge(),
            judge_min_confidence=settings.LLM_JUDGE_MIN_CONFIDENCE,
        ),
        ComponentMatchEvaluator(),
        SchemaValidityEvaluator(table_resolver=table_resolver),
        DialectValidityEvaluator(),
    ]
    return EvaluationEngine(evaluators)


def get_metrics_aggregator(
    settings: Annotated[Settings, Depends(get_settings)],
) -> MetricsAggregator:
    """Build the MetricsAggregator with configured composite weights."""
    weights = CompositeWeights(
        execution_accuracy=settings.COMPOSITE_WEIGHT_EXECUTION_ACCURACY,
        contains_accuracy=settings.COMPOSITE_WEIGHT_CONTAINS_ACCURACY,
        sql_exact_match=settings.COMPOSITE_WEIGHT_SQL_EXACT_MATCH,
        time_shift=settings.COMPOSITE_WEIGHT_TIME_SHIFT,
        component_match=settings.COMPOSITE_WEIGHT_COMPONENT_MATCH,
        schema_validity=settings.COMPOSITE_WEIGHT_SCHEMA_VALIDITY,
        dialect_validity=settings.COMPOSITE_WEIGHT_DIALECT_VALIDITY,
    )
    return MetricsAggregator(weights=weights)


# ── Use case factory ───────────────────────────────────────────────────────────


def get_run_dataset_use_case(
    settings: Annotated[Settings, Depends(get_settings)],
    langfuse_client: Annotated[Any, Depends(get_langfuse_client)],
    query_executor: Annotated[QueryExecutor, Depends(get_query_executor)],
    evaluation_engine: Annotated[EvaluationEngine, Depends(get_evaluation_engine)],
    metrics_aggregator: Annotated[MetricsAggregator, Depends(get_metrics_aggregator)],
    resolver: Annotated[BackendTableResolver, Depends(get_backend_table_resolver)],
    metadata_provider: Annotated[
        ConnectionMetadataProvider, Depends(get_connection_metadata_provider)
    ],
) -> RunDatasetEvaluationUseCase:
    """Wire all dependencies and return the fully configured use case."""

    parser = TextToSqlDatasetItemParser()
    dataset_provider = LangfuseDatasetProvider(
        client=langfuse_client,
        parser=parser,
        benchmark=_get_benchmark_provider(),
    )
    agent_client = TextToSqlAgentClient(settings=settings)
    reporter = LangfuseReporter(client=langfuse_client)

    runner = EvaluationRunner(
        dataset_provider=dataset_provider,
        agent_client=agent_client,
        query_executor=query_executor,
        reporter=reporter,
        evaluation_engine=evaluation_engine,
        metrics_aggregator=metrics_aggregator,
        max_concurrency=settings.MAX_CONCURRENT_EVALUATIONS,
        agent_timeout=settings.AGENT_TIMEOUT,
        evaluation_timeout=settings.EVALUATION_ITEM_TIMEOUT,
        metadata_provider=metadata_provider,
        agent_dialect=settings.AGENT_SQL_DIALECT,
        numeric_tolerance=settings.NUMERIC_COMPARISON_TOLERANCE,
        agent_executor=_get_agent_executor(),
        expected_on_agent_engine=settings.EXPECTED_SQL_ON_AGENT_ENGINE,
        false_negative_judge=_get_false_negative_judge(),
        judge_min_confidence=settings.LLM_JUDGE_MIN_CONFIDENCE,
        rate_limit_policy=rate_limit_policy(settings),
    )

    return RunDatasetEvaluationUseCase(
        runner=runner,
        backend_table_resolver=resolver,
    )


def get_run_mcp_dataset_use_case(
    settings: Annotated[Settings, Depends(get_settings)],
    langfuse_client: Annotated[Any, Depends(get_langfuse_client)],
    query_executor: Annotated[QueryExecutor, Depends(get_query_executor)],
    evaluation_engine: Annotated[EvaluationEngine, Depends(get_evaluation_engine)],
    metrics_aggregator: Annotated[MetricsAggregator, Depends(get_metrics_aggregator)],
    metadata_provider: Annotated[
        ConnectionMetadataProvider, Depends(get_connection_metadata_provider)
    ],
) -> RunMcpDatasetEvaluationUseCase:
    """Wire MCP agent dependencies and return the configured use case."""

    parser = TextToSqlDatasetItemParser()
    dataset_provider = LangfuseDatasetProvider(
        client=langfuse_client,
        parser=parser,
        benchmark=_get_benchmark_provider(),
    )
    agent_client = AgentRouter(
        {
            CURRENT_AGENT: McpAgentClient(settings=settings),
            DEEP_AGENT: McpAgentClient.deep_agent(settings),
            PREVIOUS_AGENT: PreviousAgentClient(settings=settings),
        }
    )
    reporter = LangfuseReporter(client=langfuse_client)

    runner = EvaluationRunner(
        dataset_provider=dataset_provider,
        agent_client=agent_client,
        query_executor=query_executor,
        reporter=reporter,
        evaluation_engine=evaluation_engine,
        metrics_aggregator=metrics_aggregator,
        max_concurrency=settings.MAX_CONCURRENT_EVALUATIONS,
        agent_timeout=settings.AGENT_TIMEOUT,
        evaluation_timeout=settings.EVALUATION_ITEM_TIMEOUT,
        metadata_provider=metadata_provider,
        agent_dialect=settings.AGENT_SQL_DIALECT,
        numeric_tolerance=settings.NUMERIC_COMPARISON_TOLERANCE,
        agent_executor=_get_agent_executor(),
        expected_on_agent_engine=settings.EXPECTED_SQL_ON_AGENT_ENGINE,
        false_negative_judge=_get_false_negative_judge(),
        judge_min_confidence=settings.LLM_JUDGE_MIN_CONFIDENCE,
        rate_limit_policy=rate_limit_policy(settings),
    )

    return RunMcpDatasetEvaluationUseCase(
        runner=runner,
        metadata_provider=metadata_provider,
        benchmark=_get_benchmark_provider(),
    )
