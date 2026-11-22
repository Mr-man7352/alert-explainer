"""Request and response models for the API. Pydantic validates every input (blueprint §9)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr

from alert_explainer.explain.schemas import AnalystView, ManagerView

Role = Literal["viewer", "analyst", "admin"]
USERNAME = r"^[a-z][a-z0-9_.-]{2,63}$"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105 - the OAuth2 token type, not a secret
    expires_in: int
    role: Role


class UserOut(BaseModel):
    username: str
    role: Role
    disabled: bool


class UserCreate(_Strict):
    username: str = Field(pattern=USERNAME)
    password: str = Field(min_length=12, max_length=256)
    role: Role


class UserUpdate(_Strict):
    role: Role | None = None
    disabled: bool | None = None
    password: str | None = Field(default=None, min_length=12, max_length=256)


class AlertSummary(BaseModel):
    alert_id: str
    timestamp: str | None
    family: str
    severity: str
    confidence: float
    affected: str | None  # the affected asset's token, e.g. HOST_03
    dst_port: int
    protocol: str
    explained: bool


class AlertPage(BaseModel):
    items: list[AlertSummary]
    page: int
    page_size: int
    total: int


class ExplanationMeta(BaseModel):
    id: int
    source: Literal["llm", "template"]
    created_at: str
    validator_passed: bool
    first_attempt_failures: list[str]
    attempts: int
    model: str | None
    prompt_version: str
    prompt_hash: str
    latency_s: float


class AlertDetail(BaseModel):
    """What a role may see. Viewers: summary + manager view. Analysts: everything, and with
    ``reveal=true`` the real identifiers."""

    view: Literal["manager", "analyst"]
    revealed: bool = False
    revealed_tokens: list[str] = Field(default_factory=list)
    alert: AlertSummary
    manager: ManagerView | None = None
    analyst: AnalystView | None = None
    alert_data: dict[str, Any] | None = None  # analysts only: the full (pseudonymised) alert
    explanation: ExplanationMeta | None = None


class DetectRequest(_Strict):
    """Flows in the CIC-IDS2017 column layout: the detector's features plus ``Source IP``,
    ``Destination IP`` (and optionally ``Source Port``, ``Timestamp``, ``Flow ID``)."""

    flows: list[dict[str, StrictFloat | StrictInt | StrictStr | None]] = Field(min_length=1)


class DetectResponse(BaseModel):
    flows_scored: int
    alerts_created: int
    alert_ids: list[str]
    by_family: dict[str, int]
    by_severity: dict[str, int]
    latency_ms: float


class AuditEntry(BaseModel):
    id: int
    ts: str
    username: str | None
    role: str | None
    action: str
    resource_id: str | None
    detail: dict[str, Any]
    prompt_hash: str | None
    model_version: str | None
    validator_result: str | None
    row_hash: str


class AuditPage(BaseModel):
    items: list[AuditEntry]
    page: int
    page_size: int
    total: int


class ChainStatus(BaseModel):
    ok: bool
    entries: int
    first_bad_id: int | None = None
    reason: str | None = None
