"""Event schemas for the transactions and decisions topics (used from M3 on)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Transaction(BaseModel):
    """One replayed transaction, keyed by txn_id on the transactions topic."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    txn_id: int = Field(ge=0)
    event_time: float = Field(
        ge=0, description="seconds since the first transaction (dataset Time)"
    )
    amount: float = Field(ge=0)
    v: list[float] = Field(min_length=28, max_length=28, description="V1..V28")
    producer_send_ts: int = Field(description="time.time_ns() when the producer sent it")


class Decision(BaseModel):
    """Decision keyed by txn_id (deduplicate by key downstream)."""

    txn_id: int
    score: float
    is_fraud: bool
    model_version: str
    shadow_is_fraud: bool | None = None
    shadow_score: float | None = None
    shadow_model_version: str | None = None
    producer_send_ts: int
    decided_ts: int
