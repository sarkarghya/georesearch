"""Tensor and column contracts for the V0 energy-only forecast dataset."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Mapping, Sequence

HISTORY_STEPS = 12
HOURS_PER_STEP = 2
FORECAST_HOURS = 24
HISTORY_LAGS_HOURS = (0, 24, 168)

# These are the twelve source features in one two-hour block. CAMPD-derived carbon
# intensity is deliberately absent: CAMPD is published too late to be a live input.
BASE_GRID_CHANNELS = (
    "demand_mwh",
    "demand_forecast_mwh",
    "total_generation_mwh",
    "coal_generation_mwh",
    "natural_gas_generation_mwh",
    "nuclear_generation_mwh",
    "hydro_generation_mwh",
    "wind_generation_mwh",
    "solar_generation_mwh",
    "petroleum_generation_mwh",
    "total_interchange_mwh",
    "neighboring_interchange_mwh",
)

HISTORY_CHANNELS = tuple(
    f"{channel}__{'recent' if lag == 0 else f'lag_{lag}h'}"
    for lag in HISTORY_LAGS_HOURS
    for channel in BASE_GRID_CHANNELS
)
CALENDAR_CHANNELS = ("hour_sin", "hour_cos", "weekday_sin", "weekday_cos")
AUXILIARY_TARGET_CHANNELS = (
    "load_mwh",
    "renewable_share",
    "fossil_generation_mwh",
)


@dataclass(frozen=True)
class HourlyPanelRow:
    """One source-normalized BA hour used to construct model examples.

    ``actual_available_time_utc`` covers observed EIA demand, generation, and
    interchange fields. The archived day-ahead forecast has its own availability
    field because its publication policy differs. CAMPD values are labels only and
    therefore do not have a feature-availability timestamp here.
    """

    ba_code: str
    observation_time_utc: datetime
    actual_available_time_utc: datetime
    demand_forecast_available_time_utc: datetime
    demand_mwh: float
    demand_forecast_mwh: float
    total_generation_mwh: float
    coal_generation_mwh: float
    natural_gas_generation_mwh: float
    nuclear_generation_mwh: float
    hydro_generation_mwh: float
    wind_generation_mwh: float
    solar_generation_mwh: float
    petroleum_generation_mwh: float
    total_interchange_mwh: float
    neighboring_interchange_mwh: float
    # Labels are optional on the hourly panel.  A missing CAMPD observation must
    # not erase an otherwise usable EIA feature hour; forecast materialization
    # rejects unlabeled target hours separately.
    carbon_intensity_g_per_kwh: float | None
    renewable_share: float | None
    fossil_generation_mwh: float
    label_quality_code: str

    def __post_init__(self) -> None:
        for field_name in (
            "observation_time_utc",
            "actual_available_time_utc",
            "demand_forecast_available_time_utc",
        ):
            value = getattr(self, field_name)
            if value.tzinfo is None or value.utcoffset() != UTC.utcoffset(value):
                raise ValueError(f"{field_name} must be timezone-aware UTC")
        for field_name in (
            *BASE_GRID_CHANNELS,
            "fossil_generation_mwh",
        ):
            value = float(getattr(self, field_name))
            if not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite")
        for field_name in ("carbon_intensity_g_per_kwh", "renewable_share"):
            value = getattr(self, field_name)
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{field_name} must be finite when present")

    @property
    def feature_values(self) -> Mapping[str, float]:
        """Return source features in the locked V0 channel order."""
        return {
            channel: float(getattr(self, channel)) for channel in BASE_GRID_CHANNELS
        }

    def available_time(self, channel: str) -> datetime:
        """Return the as-of timestamp for one feature."""
        if channel == "demand_forecast_mwh":
            return self.demand_forecast_available_time_utc
        if channel not in BASE_GRID_CHANNELS:
            raise KeyError(channel)
        return self.actual_available_time_utc

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "HourlyPanelRow":
        """Parse a row read from CSV, JSON, or Parquet."""
        values = dict(row)
        for key in (
            "observation_time_utc",
            "actual_available_time_utc",
            "demand_forecast_available_time_utc",
        ):
            if isinstance(values[key], str):
                values[key] = datetime.fromisoformat(values[key].replace("Z", "+00:00"))
            values[key] = values[key].astimezone(UTC)
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        """Serialize with stable ISO-8601 timestamps."""
        output = asdict(self)
        for key in (
            "observation_time_utc",
            "actual_available_time_utc",
            "demand_forecast_available_time_utc",
        ):
            output[key] = getattr(self, key).isoformat().replace("+00:00", "Z")
        return output


@dataclass(frozen=True)
class ForecastSample:
    """One materialized V0 forecast origin."""

    sample_id: str
    ba_code: str
    site_id: str
    site_latitude: float
    site_longitude: float
    cutoff_time_utc: datetime
    energy_history: Sequence[Sequence[float]]
    calendar_features: Sequence[Sequence[float]]
    future_known: Sequence[Sequence[float]]
    static_features: Sequence[float]
    carbon_target: Sequence[float]
    auxiliary_targets: Sequence[Sequence[float]]
    target_quality_codes: Sequence[str]

    def validate(self) -> None:
        """Fail fast if the sample violates the model tensor contract."""
        if (
            self.cutoff_time_utc.tzinfo is None
            or self.cutoff_time_utc.utcoffset() != UTC.utcoffset(self.cutoff_time_utc)
        ):
            raise ValueError("cutoff_time_utc must be timezone-aware UTC")
        _validate_matrix(
            "energy_history", self.energy_history, HISTORY_STEPS, len(HISTORY_CHANNELS)
        )
        _validate_matrix(
            "calendar_features",
            self.calendar_features,
            HISTORY_STEPS,
            len(CALENDAR_CHANNELS),
        )
        _validate_matrix("future_known", self.future_known, FORECAST_HOURS, 0)
        _validate_vector("static_features", self.static_features, 0)
        _validate_vector("carbon_target", self.carbon_target, FORECAST_HOURS)
        _validate_matrix(
            "auxiliary_targets",
            self.auxiliary_targets,
            FORECAST_HOURS,
            len(AUXILIARY_TARGET_CHANNELS),
        )
        if len(self.target_quality_codes) != FORECAST_HOURS:
            raise ValueError(
                "target_quality_codes must contain "
                f"{FORECAST_HOURS} values, got {len(self.target_quality_codes)}"
            )

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "ForecastSample":
        """Restore one sample from a Parquet row or JSON mapping."""
        values = dict(row)
        cutoff = values["cutoff_time_utc"]
        if isinstance(cutoff, str):
            cutoff = datetime.fromisoformat(cutoff.replace("Z", "+00:00"))
        values["cutoff_time_utc"] = cutoff.astimezone(UTC)
        sample = cls(**values)
        sample.validate()
        return sample

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a Parquet/JSON-friendly mapping."""
        self.validate()
        output = asdict(self)
        output["cutoff_time_utc"] = self.cutoff_time_utc.isoformat().replace(
            "+00:00", "Z"
        )
        return output


def _validate_vector(name: str, values: Sequence[float], expected: int) -> None:
    if len(values) != expected:
        raise ValueError(f"{name} must have length {expected}, got {len(values)}")
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError(f"{name} contains a non-finite value")


def _validate_matrix(
    name: str, values: Sequence[Sequence[float]], rows: int, columns: int
) -> None:
    if len(values) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(values)}")
    for index, row in enumerate(values):
        if len(row) != columns:
            raise ValueError(
                f"{name}[{index}] must have {columns} columns, got {len(row)}"
            )
        if not all(math.isfinite(float(value)) for value in row):
            raise ValueError(f"{name}[{index}] contains a non-finite value")
