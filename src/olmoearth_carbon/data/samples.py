"""Leakage-safe construction of V0 forecast origins from an hourly BA panel."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta
from statistics import fmean

from olmoearth_carbon.data.contracts import (
    BASE_GRID_CHANNELS,
    FORECAST_HOURS,
    HISTORY_LAGS_HOURS,
    HISTORY_STEPS,
    HOURS_PER_STEP,
    ForecastSample,
    HourlyPanelRow,
)


class IncompleteWindowError(ValueError):
    """Raised when an origin does not have every required input and target hour."""


def assert_features_available(
    rows: Iterable[HourlyPanelRow], cutoff_time_utc: datetime
) -> None:
    """Raise if any model feature became available after the forecast cutoff."""
    for row in rows:
        for channel in BASE_GRID_CHANNELS:
            available_time = row.available_time(channel)
            if available_time > cutoff_time_utc:
                raise ValueError(
                    f"{row.ba_code} {row.observation_time_utc.isoformat()} "
                    f"{channel} became available at {available_time.isoformat()}, "
                    f"after cutoff {cutoff_time_utc.isoformat()}"
                )


def build_forecast_sample(
    rows: Sequence[HourlyPanelRow],
    *,
    cutoff_time_utc: datetime,
    site_id: str,
    site_latitude: float,
    site_longitude: float,
) -> ForecastSample:
    """Build one 12-token, 24-hour V0 sample.

    The cutoff is the issue instant. Inputs cover the 24 complete hourly periods
    immediately before it; targets cover the 24 periods beginning at it. Each history
    token averages a two-hour block and concatenates recent, 24-hour-lagged, and
    168-hour-lagged source channels.
    """
    cutoff = _require_utc_hour(cutoff_time_utc)
    if not rows:
        raise IncompleteWindowError("cannot build a sample from an empty panel")
    ba_codes = {row.ba_code for row in rows}
    if len(ba_codes) != 1:
        raise ValueError(f"rows must contain one BA, got {sorted(ba_codes)}")
    ba_code = next(iter(ba_codes))

    by_time = {row.observation_time_utc: row for row in rows}
    if len(by_time) != len(rows):
        raise ValueError("hourly panel contains duplicate BA/timestamp rows")

    energy_history: list[list[float]] = []
    calendar_features: list[list[float]] = []
    consumed_rows: list[HourlyPanelRow] = []

    recent_start = cutoff - timedelta(hours=HISTORY_STEPS * HOURS_PER_STEP)
    for token_index in range(HISTORY_STEPS):
        block_start = recent_start + timedelta(hours=token_index * HOURS_PER_STEP)
        token_values: list[float] = []
        for lag_hours in HISTORY_LAGS_HOURS:
            lagged_start = block_start - timedelta(hours=lag_hours)
            block = [
                _get_hour(by_time, lagged_start + timedelta(hours=hour_index))
                for hour_index in range(HOURS_PER_STEP)
            ]
            consumed_rows.extend(block)
            for channel in BASE_GRID_CHANNELS:
                token_values.append(fmean(row.feature_values[channel] for row in block))
        energy_history.append(token_values)
        calendar_features.append(_calendar_encoding(block_start + timedelta(hours=1)))

    assert_features_available(consumed_rows, cutoff)

    target_rows = [
        _get_labeled_hour(by_time, cutoff + timedelta(hours=horizon))
        for horizon in range(FORECAST_HOURS)
    ]
    carbon_target = [float(row.carbon_intensity_g_per_kwh) for row in target_rows]
    auxiliary_targets = [
        [row.demand_mwh, row.renewable_share, row.fossil_generation_mwh]
        for row in target_rows
    ]

    sample = ForecastSample(
        sample_id=f"{ba_code}:{site_id}:{cutoff.isoformat()}",
        ba_code=ba_code,
        site_id=site_id,
        site_latitude=float(site_latitude),
        site_longitude=float(site_longitude),
        cutoff_time_utc=cutoff,
        energy_history=energy_history,
        calendar_features=calendar_features,
        # No V0 future-known feature is enabled until its publication timestamp can
        # be reconstructed and audited. Keep the explicit [24, 0] tensor contract.
        future_known=[[] for _ in range(FORECAST_HOURS)],
        # Coordinates remain metadata in energy-only V0; they become model inputs once
        # a geographic/static adapter is implemented and ablated.
        static_features=[],
        carbon_target=carbon_target,
        auxiliary_targets=auxiliary_targets,
        target_quality_codes=[row.label_quality_code for row in target_rows],
    )
    sample.validate()
    return sample


def build_all_forecast_samples(
    rows: Sequence[HourlyPanelRow],
    *,
    site_id: str,
    site_latitude: float,
    site_longitude: float,
    stride_hours: int = 1,
) -> list[ForecastSample]:
    """Materialize every complete origin in a single-BA panel."""
    if stride_hours <= 0:
        raise ValueError("stride_hours must be positive")
    if not rows:
        return []
    ordered = sorted(rows, key=lambda row: row.observation_time_utc)
    earliest = ordered[0].observation_time_utc
    latest = ordered[-1].observation_time_utc
    first_cutoff = earliest + timedelta(
        hours=max(HISTORY_LAGS_HOURS) + HISTORY_STEPS * HOURS_PER_STEP
    )
    last_cutoff = latest - timedelta(hours=FORECAST_HOURS - 1)

    samples = []
    cutoff = first_cutoff
    while cutoff <= last_cutoff:
        try:
            samples.append(
                build_forecast_sample(
                    ordered,
                    cutoff_time_utc=cutoff,
                    site_id=site_id,
                    site_latitude=site_latitude,
                    site_longitude=site_longitude,
                )
            )
        except IncompleteWindowError:
            pass
        cutoff += timedelta(hours=stride_hours)
    return samples


def _get_hour(
    by_time: dict[datetime, HourlyPanelRow], observation_time: datetime
) -> HourlyPanelRow:
    try:
        return by_time[observation_time]
    except KeyError as error:
        raise IncompleteWindowError(
            f"missing required hour {observation_time.isoformat()}"
        ) from error


def _get_labeled_hour(
    by_time: dict[datetime, HourlyPanelRow], observation_time: datetime
) -> HourlyPanelRow:
    """Return a target hour only when its label is present and valid."""
    row = _get_hour(by_time, observation_time)
    if row.carbon_intensity_g_per_kwh is None or row.renewable_share is None:
        raise IncompleteWindowError(
            f"missing carbon label for {observation_time.isoformat()}"
        )
    return row


def _require_utc_hour(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("cutoff_time_utc must be timezone-aware")
    value = value.astimezone(UTC)
    if value.minute or value.second or value.microsecond:
        raise ValueError("cutoff_time_utc must be aligned to an hour")
    return value


def _calendar_encoding(value: datetime) -> list[float]:
    hour_angle = 2 * math.pi * value.hour / 24
    weekday_angle = 2 * math.pi * value.weekday() / 7
    return [
        math.sin(hour_angle),
        math.cos(hour_angle),
        math.sin(weekday_angle),
        math.cos(weekday_angle),
    ]
