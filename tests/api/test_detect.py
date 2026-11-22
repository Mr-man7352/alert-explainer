"""Day 11: ``POST /detect`` input checks, storage, and one run with the real trained detector."""

from __future__ import annotations

import io
from pathlib import Path

import polars as pl
import pytest

from alert_explainer.api.services import BuilderDetection
from tests.api.conftest import WEB, Api, flow


def test_detect_creates_pseudonymised_alerts(api: Api) -> None:
    r = api.post(
        "/detect", "analyst", json={"flows": [flow(), flow(duration=500), flow("192.168.10.8")]}
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["flows_scored"] == 3 and body["alerts_created"] == 2
    assert all(int(i[2:]) > 10_000_000 for i in body["alert_ids"])  # above every dataset row
    alert = api.get(f"/alerts/{body['alert_ids'][0]}", "analyst").json()["alert_data"]
    assert alert["dst_ip"].startswith("IP_") and alert["dst_host"].startswith("HOST_")
    assert WEB.ip not in alert["provenance"]["flow_id"]
    entry = api.get("/audit?action=detect.run", "admin").json()["items"][0]
    assert entry["detail"]["alerts"] == 2 and entry["model_version"] == "fake-detector-1"
    again = api.post("/detect", "analyst", json={"flows": [flow()]}).json()
    assert again["alert_ids"][0] != body["alert_ids"][0]  # ids keep increasing


@pytest.mark.parametrize(
    ("flows", "message"),
    [
        ([{"Source IP": "172.16.0.1", "Destination IP": "192.168.10.50"}], "required column"),
        ([flow(**{"Flow Duration": "12"})], "finite number"),
        ([flow(**{"Flow Duration": True})], "valid number"),  # strict types: no bool → 1
        ([flow(**{"Source IP": "not-an-ip"})], "not an IP address"),
        ([flow()] * 51, "at most 50 flows"),
    ],
)
def test_detect_rejects_bad_input(api: Api, flows: list, message: str) -> None:
    r = api.post("/detect", "analyst", json={"flows": flows})
    assert r.status_code == 422 and message in r.text


def test_detect_rejects_unknown_top_level_fields(api: Api) -> None:
    r = api.post("/detect", "analyst", json={"flows": [flow()], "threshold": 0})
    assert r.status_code == 422


def test_parquet_upload(api: Api) -> None:
    buf = io.BytesIO()
    pl.DataFrame([flow(), flow(duration=900)]).write_parquet(buf)
    r = api.post("/detect/parquet", "analyst", files={"file": ("f.parquet", buf.getvalue())})
    assert r.status_code == 201 and r.json()["alerts_created"] == 1
    bad = api.post("/detect/parquet", "analyst", files={"file": ("f.parquet", b"not parquet")})
    assert bad.status_code == 422


def test_parquet_upload_size_cap(make_api) -> None:  # type: ignore[no-untyped-def]
    api = make_api(max_upload_bytes=1000)
    big = b"x" * 5000
    r = api.post("/detect/parquet", "analyst", files={"file": ("f.parquet", big)})
    assert r.status_code == 413


@pytest.mark.slow
def test_detect_with_the_trained_detector(make_api, pipeline_dir: Path) -> None:  # type: ignore[no-untyped-def]
    """The real path: LightGBM trained on synthetic data, AlertBuilder, deterministic severity."""
    from alert_explainer.data.inventory import Inventory
    from alert_explainer.detect.alerts import load_split_rows, run_build_alerts
    from alert_explainer.detect.lgbm import train_lgbm

    d = pipeline_dir
    if not (d / "models" / "lgbm" / "meta.json").exists():
        train_lgbm(d / "processed", d / "models", d / "reports", grid="quick",
                   grid_benign_cap=500, max_rounds=60, patience=10)  # fmt: skip
    run_build_alerts(d / "processed", d / "models", d, d / "reports", model="lgbm", n=5, seed=0)
    api = make_api(models_dir=d / "models", data_dir=d)
    inventory = Inventory.load(d / "inventory.csv")
    api.services.inventory_factory = lambda: inventory
    api.services._cache.clear()
    api.services.detection_factory = lambda svc: BuilderDetection(svc.settings, inventory)

    rows = load_split_rows(d / "processed", "test")
    attacks = rows.filter(pl.col("family") != "BENIGN").head(20)
    features = api.services.detection.features
    flows = [
        {k: v for k, v in r.items() if k in {*features, "Source IP", "Destination IP",
                                               "Source Port", "Timestamp", "Flow ID"}}
        for r in attacks.to_dicts()
    ]  # fmt: skip
    r = api.post("/detect", "analyst", json={"flows": flows})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["alerts_created"] > 0
    detail = api.get(f"/alerts/{body['alert_ids'][0]}", "analyst").json()
    assert detail["alert"]["severity"] in ("Low", "Medium", "High", "Critical")
    assert detail["alert_data"]["top_features"] and detail["alert_data"]["src_ip"].startswith("IP_")
