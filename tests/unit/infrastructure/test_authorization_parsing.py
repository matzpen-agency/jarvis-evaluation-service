"""An item that says who the run is as, and what that user may see, is read strictly: a mistake must not pass quietly."""

import pytest

from src.infrastructure.langfuse.text_to_sql_dataset_item_parser import (
    DatasetItemParseError,
    TextToSqlDatasetItemParser,
)


def raw(authorization=None, **extra):
    item = {
        "id": "i1",
        "input": {"query": "q"},
        "expected_output": {"sql": "SELECT 1"},
        "metadata": {},
    }
    if authorization is not None:
        item["metadata"]["authorization"] = authorization
    return {**item, **extra}


def test_an_item_without_authorization_has_no_spec():
    assert TextToSqlDatasetItemParser().parse(raw()).authorization is None


def test_a_filtered_item_is_read():
    spec = (
        TextToSqlDatasetItemParser()
        .parse(
            raw(
                {
                    "principal": "maya",
                    "expectation": "filtered",
                    "unrestricted_sql": "SELECT 2",
                }
            )
        )
        .authorization
    )
    assert (spec.principal, spec.expectation, spec.unrestricted_sql) == (
        "maya",
        "filtered",
        "SELECT 2",
    )


def test_a_denied_item_needs_no_unrestricted_sql():
    spec = (
        TextToSqlDatasetItemParser()
        .parse(raw({"principal": "tal", "expectation": "denied"}))
        .authorization
    )
    assert spec.expectation == "denied" and spec.unrestricted_sql is None


@pytest.mark.parametrize(
    "bad",
    [
        {"expectation": "filtered", "unrestricted_sql": "SELECT 2"},  # no principal
        {"principal": "", "expectation": "denied"},
        {"principal": "maya", "expectation": "maybe"},
        {"principal": "maya"},
        {
            "principal": "maya",
            "expectation": "filtered",
        },  # nothing to tell leaked rows by
        "maya",
    ],
)
def test_a_malformed_spec_is_rejected(bad):
    with pytest.raises(DatasetItemParseError):
        TextToSqlDatasetItemParser().parse(raw(bad))
