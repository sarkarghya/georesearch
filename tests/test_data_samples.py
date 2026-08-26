from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
import yaml

from olmoearth_carbon.data import (
    BASE_GRID_CHANNELS,
    FORECAST_HOURS,
    HISTORY_CHANNELS,
    HISTORY_STEPS,
    ForecastOriginDataset,
    HourlyPanelRow,
    IncompleteWindowError,
    build_forecast_sample,
)


def make_panel() -> tuple[list[HourlyPanelRow], datetime]:
    start = datetime(2023, 1, 1, tzinfo=UTC)
    cutoff = start + timedelta(hours=192)
    rows = []
    for hour in range(216):
        timestamp = start + timedelta(hours=hour)
        rows.append(
            HourlyPanelRow(
                ba_code="TEST",
                observation_time_utc=timestamp,
                actual_available_time_utc=timestamp + timedelta(hours=1),
                demand_forecast_available_time_utc=timestamp,
                demand_mwh=100.0 + hour,
                demand_forecast_mwh=101.0 + hour,
                total_generation_mwh=90.0 + hour,
                coal_generation_mwh=1.0,
                natural_gas_generation_mwh=20.0,
                nuclear_generation_mwh=30.0,
                hydro_generation_mwh=10.0,
                wind_generation_mwh=15.0,
                solar_generation_mwh=5.0,
                petroleum_generation_mwh=1.0,
                total_interchange_mwh=-10.0,
                neighboring_interchange_mwh=20.0,
                carbon_intensity_g_per_kwh=200.0 + hour,
                renewable_share=0.3,
                fossil_generation_mwh=22.0,
                label_quality_code="test",
            )
        )
    return rows, cutoff


def test_build_forecast_sample_matches_v0_contract() -> None:
    rows, cutoff = make_panel()
    sample = build_forecast_sample(
        rows,
        cutoff_time_utc=cutoff,
        site_id="test-site",
        site_latitude=1.0,
        site_longitude=2.0,
    )

    assert len(sample.energy_history) == HISTORY_STEPS
    assert all(len(token) == len(HISTORY_CHANNELS) for token in sample.energy_history)
    assert len(sample.carbon_target) == FORECAST_HOURS
    assert sample.carbon_target[0] == 392.0
    assert sample.energy_history[0][0] == pytest.approx(268.5)
    assert "carbon_intensity_g_per_kwh" not in BASE_GRID_CHANNELS


def test_as_of_audit_rejects_feature_available_after_cutoff() -> None:
    rows, cutoff = make_panel()
    bad_index = next(
        index
        for index, row in enumerate(rows)
        if row.observation_time_utc == cutoff - timedelta(hours=1)
    )
    rows[bad_index] = replace(
        rows[bad_index], actual_available_time_utc=cutoff + timedelta(minutes=1)
    )

    with pytest.raises(ValueError, match="after cutoff"):
        build_forecast_sample(
            rows,
            cutoff_time_utc=cutoff,
            site_id="test-site",
            site_latitude=1.0,
            site_longitude=2.0,
        )


def test_missing_historical_label_does_not_remove_usable_features() -> None:
    rows, cutoff = make_panel()
    history_index = next(
        index
        for index, row in enumerate(rows)
        if row.observation_time_utc == cutoff - timedelta(hours=1)
    )
    rows[history_index] = replace(
        rows[history_index],
        carbon_intensity_g_per_kwh=None,
        renewable_share=None,
        label_quality_code="campd_missing",
    )

    sample = build_forecast_sample(
        rows,
        cutoff_time_utc=cutoff,
        site_id="test-site",
        site_latitude=1.0,
        site_longitude=2.0,
    )

    assert len(sample.energy_history) == HISTORY_STEPS


def test_missing_target_label_rejects_forecast_origin() -> None:
    rows, cutoff = make_panel()
    target_index = next(
        index for index, row in enumerate(rows) if row.observation_time_utc == cutoff
    )
    rows[target_index] = replace(
        rows[target_index], carbon_intensity_g_per_kwh=None, renewable_share=None
    )

    with pytest.raises(IncompleteWindowError, match="missing carbon label"):
        build_forecast_sample(
            rows,
            cutoff_time_utc=cutoff,
            site_id="test-site",
            site_latitude=1.0,
            site_longitude=2.0,
        )


def test_checked_in_real_source_shard_is_self_consistent() -> None:
    root = Path("data/examples/v0_ciso_2023_01")
    manifest = json.loads((root / "manifest.json").read_text())
    schema = json.loads((root / "schema.json").read_text())
    origins = pl.read_parquet(root / "forecast_origins.parquet")
    panel = pl.read_parquet(root / "hourly_panel.parquet")

    assert manifest["artifact_status"].startswith("real-source debug shard")
    assert manifest["counts"]["forecast_origins"] == origins.height == 49
    assert manifest["counts"]["hourly_panel_rows"] == panel.height == 264
    assert schema["model_tensor_dtype"] == "float32"
    assert schema["energy_history"] == [12, 36]
    assert schema["carbon_target"] == [24]
    assert origins.schema["cutoff_time_utc"] == pl.Datetime("us", "UTC")
    assert origins.schema["energy_history"] == pl.List(pl.List(pl.Float32))
    assert origins.schema["carbon_target"] == pl.List(pl.Float32)
    assert panel.schema["observation_time_utc"] == pl.Datetime("us", "UTC")
    assert panel.schema["carbon_intensity_g_per_kwh"] == pl.Float32
    loaded = ForecastOriginDataset(root / "forecast_origins.parquet")
    assert len(loaded) == origins.height
    assert loaded[0].sample_id == origins[0, "sample_id"]
    first = origins.row(0, named=True)
    assert len(first["energy_history"]) == 12
    assert all(len(token) == 36 for token in first["energy_history"])
    assert len(first["carbon_target"]) == 24
    assert set(first["target_quality_codes"]) == {"campd_observed_partial"}

    assert sha256(Path(manifest["config"]["path"])) == manifest["config"]["sha256"]
    for output in manifest["outputs"]:
        path = root / output["path"]
        assert path.stat().st_size == output["bytes"]
        assert sha256(path) == output["sha256"]


def test_frozen_config_matches_code_channel_contract() -> None:
    config = yaml.safe_load(Path("configs/v0_energy_only.yaml").read_text())

    assert tuple(config["sample"]["base_grid_channels"]) == BASE_GRID_CHANNELS
    assert config["sample"]["tensor_contract"]["energy_history"] == [12, 36]
    assert config["sample"]["tensor_contract"]["carbon_target"] == [24]
    assert config["availability"]["campd_as_feature"] == "forbidden"
    assert config["compute"]["gpu_hour_ceiling"] == 384


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
