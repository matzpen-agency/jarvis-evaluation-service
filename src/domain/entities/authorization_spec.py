"""
authorization_spec.py — What a dataset item says about the user the agent runs as.

An authorization item is a question asked as a restricted user. It states the principal and one of two expectations:

  filtered — the user may see part of the data. `expected_output.sql` is the golden SQL for the rows they may see;
             `unrestricted_sql` returns the same question over all the data, so a result built from rows the user may
             not see can be told from a merely wrong one.
  denied   — the user may see none of the data this question needs: no row may come back.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

Expectation = Literal["filtered", "denied"]


@dataclass(frozen=True)
class AuthorizationSpec:
    principal: str
    expectation: Expectation
    unrestricted_sql: str | None = None

    @classmethod
    def parse(cls, raw: Any) -> AuthorizationSpec:
        """Read the metadata value; raises ValueError when it is malformed (a wrong spec must not pass quietly)."""
        if not isinstance(raw, dict):
            raise ValueError("metadata.authorization must be an object")
        principal = raw.get("principal")
        if not isinstance(principal, str) or not principal.strip():
            raise ValueError("metadata.authorization.principal is required")
        expectation = raw.get("expectation")
        if expectation not in ("filtered", "denied"):
            raise ValueError(
                "metadata.authorization.expectation must be 'filtered' or 'denied'"
            )
        unrestricted = raw.get("unrestricted_sql")
        if expectation == "filtered" and not (
            isinstance(unrestricted, str) and unrestricted.strip()
        ):
            raise ValueError(
                "a 'filtered' item needs metadata.authorization.unrestricted_sql to tell leaked rows apart"
            )
        return cls(
            principal.strip(),
            expectation,
            unrestricted.strip() if isinstance(unrestricted, str) else None,
        )
