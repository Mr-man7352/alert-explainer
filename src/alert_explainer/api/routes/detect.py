"""``POST /detect`` (JSON) and ``POST /detect/parquet`` (file upload), analyst only.

Flows are scored by the saved detector; each flagged flow becomes an alert (deterministic
severity, attributions, ATT&CK techniques) and is stored pseudonymised. No LLM is involved:
explanations are generated separately (``POST /alerts/{id}/explain``) so a burst of traffic cannot
queue hundreds of slow LLM calls.

Inputs are checked before the detector sees them: row count, required columns, numeric and
finite feature values, IP address syntax, and an upload size cap.
"""

from __future__ import annotations

import io
import ipaddress
import math
import time
from collections import Counter
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from sqlalchemy.orm import Session

from alert_explainer.api import audit
from alert_explainer.api.deps import (
    CurrentUser,
    analyst_only,
    get_services,
    get_session,
    limit,
    limiter,
)
from alert_explainer.api.schemas import DetectRequest, DetectResponse
from alert_explainer.api.services import Services, ServiceUnavailable
from alert_explainer.api.store import next_api_row_id, store_alert

router = APIRouter(tags=["detect"])
OPTIONAL_META = ("Flow ID", "Source Port", "Timestamp")
IP_COLUMNS = ("Source IP", "Destination IP")


def _bad(detail: str) -> HTTPException:
    return HTTPException(422, detail)


def validate_rows(rows: list[dict[str, Any]], features: list[str], max_rows: int) -> list[dict]:
    if len(rows) > max_rows:
        raise _bad(f"at most {max_rows} flows per request")
    clean: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        missing = [c for c in (*IP_COLUMNS, *features) if c not in row or row[c] is None]
        if missing:
            shown = ", ".join(missing[:5]) + (" …" if len(missing) > 5 else "")
            raise _bad(f"flow {i}: {len(missing)} required column(s) missing: {shown}")
        out: dict[str, Any] = {}
        for c in IP_COLUMNS:
            try:
                out[c] = str(ipaddress.ip_address(str(row[c]).strip()))
            except ValueError:
                raise _bad(f"flow {i}: {c} is not an IP address") from None
        for c in features:
            v = row[c]
            if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
                raise _bad(f"flow {i}: {c} must be a finite number")
            out[c] = float(v)
        port = row.get("Source Port")
        out["Source Port"] = (
            int(port) if isinstance(port, int | float) and 0 <= port < 65536 else None
        )
        for c in ("Flow ID", "Timestamp"):
            v = row.get(c)
            out[c] = str(v)[:64] if v is not None else None
        clean.append(out)
    return clean


def _run(
    rows: list[dict[str, Any]], user: CurrentUser, svc: Services, session: Session, source: str
) -> DetectResponse:
    import polars as pl

    try:
        detection = svc.detection
    except ServiceUnavailable as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e
    clean = validate_rows(rows, detection.features, svc.settings.max_flows_per_request)
    start = next_api_row_id(session)
    for k, row in enumerate(clean):
        row["row_id"] = start + k
    t0 = time.perf_counter()
    df = pl.DataFrame(clean, infer_schema_length=None)
    alerts = detection.detect(df)
    stored = [store_alert(session, a, svc.pseudonymiser, user.username) for a in alerts]
    ids = [r.alert_id for r in stored if r is not None]
    latency = round((time.perf_counter() - t0) * 1000, 2)
    response = DetectResponse(
        flows_scored=len(clean),
        alerts_created=len(ids),
        alert_ids=ids,
        by_family=dict(Counter(a.family for a in alerts)),
        by_severity=dict(Counter(a.severity for a in alerts)),
        latency_ms=latency,
    )
    audit.record(
        session,
        "detect.run",
        user.username,
        user.role,
        detail={
            "source": source,
            "flows": len(clean),
            "alerts": len(ids),
            "alert_ids": ids[:50],
            "by_severity": response.by_severity,
        },
        model_version=detection.version,
    )
    session.commit()
    return response


@router.post("/detect", response_model=DetectResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit(limit("detect"))
def detect_json(
    request: Request,
    body: DetectRequest,
    user: CurrentUser = Depends(analyst_only),
    svc: Services = Depends(get_services),
    session: Session = Depends(get_session),
) -> DetectResponse:
    return _run(body.flows, user, svc, session, "json")


@router.post("/detect/parquet", response_model=DetectResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit(limit("detect"))
def detect_parquet(
    request: Request,
    file: UploadFile = File(...),
    user: CurrentUser = Depends(analyst_only),
    svc: Services = Depends(get_services),
    session: Session = Depends(get_session),
) -> DetectResponse:
    import polars as pl

    cap = svc.settings.max_upload_bytes
    data = file.file.read(cap + 1)
    if len(data) > cap:
        raise HTTPException(413, f"upload over {cap} bytes")
    try:
        df = pl.read_parquet(io.BytesIO(data))
    except Exception:
        raise _bad("not a readable Parquet file") from None
    if df.height > svc.settings.max_flows_per_request:
        raise _bad(f"at most {svc.settings.max_flows_per_request} flows per request")
    return _run(df.to_dicts(), user, svc, session, "parquet")
