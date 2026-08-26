"""Offline reader for materialized V0 forecast-origin Parquet shards."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import polars as pl

from olmoearth_carbon.data.contracts import ForecastSample


class ForecastOriginDataset(Sequence[ForecastSample]):
    """A small dependency-light dataset for the V0 training boundary.

    It deliberately returns the project's validated ``ForecastSample`` objects rather
    than silently converting them to a framework-specific batch. The eventual PyTorch
    collate function can convert these fields to tensors while preserving the exact
    same on-disk contract for baselines, smoke tests, and neural training.
    """

    def __init__(self, parquet_path: str | Path) -> None:
        self.path = Path(parquet_path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        table = pl.read_parquet(self.path)
        self._samples = tuple(
            ForecastSample.from_mapping(row) for row in table.iter_rows(named=True)
        )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> ForecastSample:
        return self._samples[index]

    def __iter__(self) -> Iterator[ForecastSample]:
        return iter(self._samples)
