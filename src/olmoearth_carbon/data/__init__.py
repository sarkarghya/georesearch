"""Data contracts and builders for carbon-intensity forecasting."""

from olmoearth_carbon.data.contracts import (
    AUXILIARY_TARGET_CHANNELS,
    BASE_GRID_CHANNELS,
    CALENDAR_CHANNELS,
    FORECAST_HOURS,
    HISTORY_CHANNELS,
    HISTORY_LAGS_HOURS,
    HISTORY_STEPS,
    ForecastSample,
    HourlyPanelRow,
)
from olmoearth_carbon.data.dataset import ForecastOriginDataset
from olmoearth_carbon.data.samples import (
    IncompleteWindowError,
    assert_features_available,
    build_all_forecast_samples,
    build_forecast_sample,
)

__all__ = [
    "AUXILIARY_TARGET_CHANNELS",
    "BASE_GRID_CHANNELS",
    "CALENDAR_CHANNELS",
    "FORECAST_HOURS",
    "HISTORY_CHANNELS",
    "HISTORY_LAGS_HOURS",
    "HISTORY_STEPS",
    "ForecastOriginDataset",
    "ForecastSample",
    "HourlyPanelRow",
    "IncompleteWindowError",
    "assert_features_available",
    "build_all_forecast_samples",
    "build_forecast_sample",
]
