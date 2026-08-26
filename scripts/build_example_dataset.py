#!/usr/bin/env python3
"""Build a real, source-derived CISO debug shard for the V0 tensor contract.

This script intentionally produces a small overfit/smoke-test dataset, not a benchmark
or data-readiness-gate artifact. It reads previously downloaded EIA-930, EPA CAMPD,
and eGRID records from a local cache, keeps source hashes, builds hourly
direct-operational carbon labels, and materializes forecast origins through the same
leakage audit used by the future full shard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import fields
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl
from openpyxl import load_workbook

from olmoearth_carbon.data import (
    AUXILIARY_TARGET_CHANNELS,
    BASE_GRID_CHANNELS,
    CALENDAR_CHANNELS,
    HISTORY_CHANNELS,
    ForecastSample,
    HourlyPanelRow,
    build_all_forecast_samples,
)

EGRID_URL = (
    "https://www.epa.gov/system/files/documents/2025-06/egrid2023_data_rev2.xlsx"
)
SHORT_TON_TO_KG = 907.18474
EGRID_SHEET = "PLNT23"
ACTUAL_REPORTING_LAG = timedelta(hours=1)
EPA_STANDARD_TIME_OFFSETS = {"CA": -8, "NV": -8, "OK": -6, "TX": -6}

REGION_TYPES = {
    "D": "demand_mwh",
    "DF": "demand_forecast_mwh",
    "NG": "total_generation_mwh",
    "TI": "total_interchange_mwh",
}
FUEL_TYPES = {
    "COL": "coal_generation_mwh",
    "NG": "natural_gas_generation_mwh",
    "NUC": "nuclear_generation_mwh",
    "WAT": "hydro_generation_mwh",
    "WND": "wind_generation_mwh",
    "SUN": "solar_generation_mwh",
    "OIL": "petroleum_generation_mwh",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ba", default="CISO")
    parser.add_argument("--start", default="2023-01-01T00:00:00Z")
    parser.add_argument("--end", default="2023-01-12T00:00:00Z")
    parser.add_argument("--site-id", default="ciso-sanjose-reference")
    parser.add_argument("--site-latitude", type=float, default=37.3382)
    parser.add_argument("--site-longitude", type=float, default=-121.8863)
    parser.add_argument("--stride-hours", type=int, default=1)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/examples/v0_ciso_2023_01")
    )
    parser.add_argument(
        "--raw-cache",
        type=Path,
        required=True,
        help="Directory containing previously downloaded source responses.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = parse_utc(args.start)
    end = parse_utc(args.end)
    if end <= start:
        raise ValueError("--end must be later than --start")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.raw_cache.is_dir():
        raise FileNotFoundError(
            f"local source cache does not exist: {args.raw_cache}; download the "
            "source files before running this builder"
        )

    retrieved_at = datetime.now(UTC)
    source_records: list[dict[str, Any]] = []
    egrid_path, egrid_source = load_cached_egrid(args.raw_cache)
    source_records.append(egrid_source)
    crosswalk = read_egrid_crosswalk(egrid_path, args.ba)
    if not crosswalk:
        raise RuntimeError(f"eGRID has no CAMPD plants mapped to {args.ba}")

    region_rows, source = load_cached_eia_dataset(
        route="region-data",
        ba=args.ba,
        facets={"type": list(REGION_TYPES)},
        start=start,
        end=end,
        raw_cache=args.raw_cache,
    )
    source_records.extend(source)
    fuel_rows, source = load_cached_eia_dataset(
        route="fuel-type-data",
        ba=args.ba,
        facets={"fueltype": list(FUEL_TYPES)},
        start=start,
        end=end,
        raw_cache=args.raw_cache,
    )
    source_records.extend(source)
    interchange_rows, source = load_cached_eia_dataset(
        route="interchange-data",
        ba=args.ba,
        facets={},
        start=start,
        end=end,
        raw_cache=args.raw_cache,
    )
    source_records.extend(source)

    campd_begin = (start - timedelta(days=1)).date()
    campd_end = end.date()
    campd_rows, source = load_cached_campd(
        facility_ids=[row["facility_id"] for row in crosswalk],
        begin=campd_begin,
        end=campd_end,
        raw_cache=args.raw_cache,
    )
    source_records.extend(source)

    panel_dicts, quality_rows = build_hourly_panel(
        ba=args.ba,
        start=start,
        end=end,
        region_rows=region_rows,
        fuel_rows=fuel_rows,
        interchange_rows=interchange_rows,
        campd_rows=campd_rows,
        facility_ids={int(row["facility_id"]) for row in crosswalk},
    )
    panel_rows = [hourly_row_from_mapping(row) for row in panel_dicts]
    samples = build_all_forecast_samples(
        panel_rows,
        site_id=args.site_id,
        site_latitude=args.site_latitude,
        site_longitude=args.site_longitude,
        stride_hours=args.stride_hours,
    )
    if not samples:
        raise RuntimeError("no complete forecast origins were produced")

    outputs = write_outputs(
        output_dir=args.output_dir,
        panel_rows=panel_rows,
        quality_rows=quality_rows,
        crosswalk=crosswalk,
        samples=samples,
    )
    config_path = Path("configs/v0_energy_only.yaml")
    manifest = {
        "schema_version": "v0.1",
        "artifact_status": "real-source debug shard; not a data-readiness-gate dataset",
        "ba_code": args.ba,
        "site": {
            "site_id": args.site_id,
            "latitude": args.site_latitude,
            "longitude": args.site_longitude,
            "role": "representative BA point; not a claimed production data center",
        },
        "coverage_utc": {"start": iso(start), "end_exclusive": iso(end)},
        "retrieved_at_utc": iso(retrieved_at),
        "source_queries": source_records,
        "assumptions": {
            "campd_time": "operating date/hour interpreted in fixed local standard time",
            "campd_state_offsets_hours": EPA_STANDARD_TIME_OFFSETS,
            "actual_feature_availability": "EIA observation_time + 1 hour (conservative provisional policy)",
            "archived_demand_forecast_availability": "forecasted period start; future-known branch remains disabled",
            "label": "CAMPD-observed direct CO2 short tons / EIA BA total net generation",
            "coverage_adjustment": "none",
            "neighboring_interchange": "sum of absolute directional interchange values",
        },
        "config": {
            "path": str(config_path),
            "sha256": sha256_file(config_path) if config_path.exists() else None,
        },
        "counts": {
            "hourly_panel_rows": len(panel_rows),
            "forecast_origins": len(samples),
            "mapped_campd_plants": len(crosswalk),
            "ba_days": len(panel_rows) / 24,
        },
        "outputs": outputs,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(
        f"wrote {len(samples)} real-source forecast origins and "
        f"{len(panel_rows)} BA hours to {args.output_dir}"
    )


def load_cached_egrid(raw_cache: Path) -> tuple[Path, dict[str, Any]]:
    cache_path = raw_cache / "egrid2023_data_rev2.xlsx"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"cached eGRID workbook not found at {cache_path}; download it "
            "before running this builder"
        )
    payload = cache_path.read_bytes()
    return cache_path, source_metadata(
        name="EPA eGRID 2023 revision 2",
        url=str(cache_path),
        params={},
        payload=payload,
    )


def read_egrid_crosswalk(path: Path, ba: str) -> list[dict[str, Any]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    worksheet = workbook[EGRID_SHEET]
    iterator = worksheet.iter_rows(values_only=True)
    descriptions = next(iterator)
    codes = next(iterator)
    index = {str(code): idx for idx, code in enumerate(codes) if code is not None}
    rows = []
    for values in iterator:
        if values[index["BACODE"]] != ba or values[index["CAPDFLAG"]] != "Yes":
            continue
        rows.append(
            {
                "facility_id": int(values[index["ORISPL"]]),
                "plant_name": values[index["PNAME"]],
                "state": values[index["PSTATABB"]],
                "ba_code": values[index["BACODE"]],
                "mapping_year": int(values[index["YEAR"]]),
                "latitude": values[index["LAT"]],
                "longitude": values[index["LON"]],
                "mapping_source": "eGRID2023 revision 2 PLNT23",
                "mapping_description": descriptions[index["BACODE"]],
            }
        )
    workbook.close()
    return sorted(rows, key=lambda row: row["facility_id"])


def load_cached_eia_dataset(
    *,
    route: str,
    ba: str,
    facets: dict[str, list[str]],
    start: datetime,
    end: datetime,
    raw_cache: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    facet_params: list[tuple[str, str]] = []
    respondent_facet = "fromba" if route == "interchange-data" else "respondent"
    facet_params.append((f"facets[{respondent_facet}][]", ba))
    for facet_name, values in facets.items():
        facet_params.extend((f"facets[{facet_name}][]", value) for value in values)

    rows: list[dict[str, Any]] = []
    sources = []
    offset = 0
    while True:
        public_params = [
            ("frequency", "hourly"),
            ("data[0]", "value"),
            *facet_params,
            ("start", start.strftime("%Y-%m-%dT%H")),
            ("end", end.strftime("%Y-%m-%dT%H")),
            ("sort[0][column]", "period"),
            ("sort[0][direction]", "asc"),
            ("offset", str(offset)),
            ("length", "5000"),
        ]
        cache_path = (
            raw_cache / f"eia_{route}_{ba}_{offset}.json" if raw_cache else None
        )
        payload, data = get_cached_json(cache_path)
        batch = data["response"]["data"]
        rows.extend(batch)
        sources.append(
            source_metadata(
                name=f"EIA-930 {route}",
                url=str(cache_path),
                params=public_params,
                payload=payload,
                rows=len(batch),
            )
        )
        total = int(data["response"]["total"])
        offset += len(batch)
        if not batch or offset >= total:
            break
    return rows, sources


def load_cached_campd(
    *,
    facility_ids: list[int],
    begin: date,
    end: date,
    raw_cache: Path | None,
    chunk_size: int = 15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    sources = []
    for chunk_index, start_index in enumerate(range(0, len(facility_ids), chunk_size)):
        chunk = facility_ids[start_index : start_index + chunk_size]
        public_params = {
            "beginDate": begin.isoformat(),
            "endDate": end.isoformat(),
            "facilityId": "|".join(str(value) for value in chunk),
        }
        cache_path = (
            raw_cache / f"campd_{begin}_{end}_chunk{chunk_index:02d}.json"
            if raw_cache
            else None
        )
        payload, data = get_cached_json(cache_path)
        rows.extend(data)
        sources.append(
            source_metadata(
                name="EPA CAMPD apportioned hourly emissions",
                url=str(cache_path),
                params=public_params,
                payload=payload,
                rows=len(data),
            )
        )
    return rows, sources


def get_cached_json(cache_path: Path | None) -> tuple[bytes, Any]:
    if cache_path is None or not cache_path.exists():
        raise FileNotFoundError(
            f"cached source response not found at {cache_path}; download it "
            "before running this builder"
        )
    payload = cache_path.read_bytes()
    return payload, json.loads(payload)


def build_hourly_panel(
    *,
    ba: str,
    start: datetime,
    end: datetime,
    region_rows: list[dict[str, Any]],
    fuel_rows: list[dict[str, Any]],
    interchange_rows: list[dict[str, Any]],
    campd_rows: list[dict[str, Any]],
    facility_ids: set[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    features: dict[datetime, dict[str, float]] = defaultdict(dict)
    for row in region_rows:
        timestamp = eia_timestamp(row["period"])
        if start <= timestamp < end and row["type"] in REGION_TYPES:
            features[timestamp][REGION_TYPES[row["type"]]] = float(row["value"])
    for row in fuel_rows:
        timestamp = eia_timestamp(row["period"])
        if start <= timestamp < end and row["fueltype"] in FUEL_TYPES:
            features[timestamp][FUEL_TYPES[row["fueltype"]]] = float(row["value"])

    neighbor_values: dict[datetime, list[float]] = defaultdict(list)
    for row in interchange_rows:
        timestamp = eia_timestamp(row["period"])
        if start <= timestamp < end and row["value"] is not None:
            neighbor_values[timestamp].append(float(row["value"]))
    for timestamp, values in neighbor_values.items():
        features[timestamp]["neighboring_interchange_mwh"] = sum(
            abs(value) for value in values
        )

    campd: dict[datetime, dict[str, Any]] = defaultdict(
        lambda: {
            "co2_short_tons": 0.0,
            "campd_gross_load_mwh": 0.0,
            "unit_hours": 0,
            "operating_missing_co2_unit_hours": 0,
            "facilities": set(),
        }
    )
    for row in campd_rows:
        facility_id = int(row["facilityId"])
        if facility_id not in facility_ids:
            continue
        state = row["stateCode"]
        if state not in EPA_STANDARD_TIME_OFFSETS:
            raise ValueError(f"no fixed standard-time offset configured for {state}")
        local_hour = datetime.fromisoformat(row["date"]) + timedelta(
            hours=int(row["hour"])
        )
        local_zone = timezone(timedelta(hours=EPA_STANDARD_TIME_OFFSETS[state]))
        timestamp = local_hour.replace(tzinfo=local_zone).astimezone(UTC)
        values = campd[timestamp]
        values["unit_hours"] += 1
        values["facilities"].add(facility_id)
        if row.get("co2Mass") is not None:
            values["co2_short_tons"] += float(row["co2Mass"])
        elif float(row.get("opTime") or 0) > 0:
            values["operating_missing_co2_unit_hours"] += 1
        if row.get("grossLoad") is not None:
            values["campd_gross_load_mwh"] += float(row["grossLoad"])

    panel = []
    quality = []
    required = set(BASE_GRID_CHANNELS)
    timestamp = start
    while timestamp < end:
        hour_features = features.get(timestamp, {})
        missing = sorted(required - hour_features.keys())
        emission = campd.get(timestamp)
        if missing:
            timestamp += timedelta(hours=1)
            continue
        generation = hour_features["total_generation_mwh"]
        renewables = sum(
            hour_features[channel]
            for channel in (
                "hydro_generation_mwh",
                "wind_generation_mwh",
                "solar_generation_mwh",
            )
        )
        fossil = sum(
            hour_features[channel]
            for channel in (
                "coal_generation_mwh",
                "natural_gas_generation_mwh",
                "petroleum_generation_mwh",
            )
        )
        co2_short_tons = emission["co2_short_tons"] if emission else None
        if generation > 0 and emission is not None:
            carbon = co2_short_tons * SHORT_TON_TO_KG / generation
            renewable_share = renewables / generation
            label_quality_code = "campd_observed_partial"
        else:
            carbon = None
            renewable_share = None
            label_quality_code = (
                "campd_missing"
                if emission is None
                else "invalid_generation_denominator"
            )
        gross_load = emission["campd_gross_load_mwh"] if emission else None
        facilities = len(emission["facilities"]) if emission else 0
        unit_hours = emission["unit_hours"] if emission else 0
        missing_co2_unit_hours = (
            emission["operating_missing_co2_unit_hours"] if emission else 0
        )
        row = {
            "ba_code": ba,
            "observation_time_utc": iso(timestamp),
            "actual_available_time_utc": iso(timestamp + ACTUAL_REPORTING_LAG),
            # This conservative time is sufficient for the historical branch. The
            # future-known branch stays disabled until original publications are audited.
            "demand_forecast_available_time_utc": iso(timestamp),
            **hour_features,
            "carbon_intensity_g_per_kwh": carbon,
            "renewable_share": renewable_share,
            "fossil_generation_mwh": fossil,
            "label_quality_code": label_quality_code,
        }
        panel.append(row)
        quality.append(
            {
                "ba_code": ba,
                "observation_time_utc": iso(timestamp),
                "campd_observed_co2_short_tons": co2_short_tons,
                "coverage_adjusted_co2_short_tons": None,
                "eia_total_generation_mwh": generation,
                "campd_gross_load_mwh": gross_load,
                "gross_to_net_generation_proxy": (
                    gross_load / generation
                    if gross_load is not None and generation > 0
                    else None
                ),
                "reporting_facility_count": facilities,
                "campd_unit_hours": unit_hours,
                "operating_missing_co2_unit_hours": missing_co2_unit_hours,
                "label_quality_code": label_quality_code,
            }
        )
        timestamp += timedelta(hours=1)
    return panel, quality


def hourly_row_from_mapping(row: dict[str, Any]) -> HourlyPanelRow:
    allowed = {field.name for field in fields(HourlyPanelRow)}
    return HourlyPanelRow.from_mapping(
        {key: value for key, value in row.items() if key in allowed}
    )


def write_outputs(
    *,
    output_dir: Path,
    panel_rows: list[HourlyPanelRow],
    quality_rows: list[dict[str, Any]],
    crosswalk: list[dict[str, Any]],
    samples: list[ForecastSample],
) -> list[dict[str, Any]]:
    paths_and_rows = []
    artifacts = {
        "hourly_panel.parquet": (
            [row.to_dict() for row in panel_rows],
            len(panel_rows),
        ),
        "label_quality.parquet": (quality_rows, len(quality_rows)),
        "plant_ba_crosswalk.parquet": (crosswalk, len(crosswalk)),
        "forecast_origins.parquet": (
            [sample.to_dict() for sample in samples],
            len(samples),
        ),
    }
    for filename, (records, row_count) in artifacts.items():
        path = output_dir / filename
        frame = pl.DataFrame(records)
        timestamp_columns = {
            "hourly_panel.parquet": [
                "observation_time_utc",
                "actual_available_time_utc",
                "demand_forecast_available_time_utc",
            ],
            "label_quality.parquet": ["observation_time_utc"],
            "forecast_origins.parquet": ["cutoff_time_utc"],
        }.get(filename, [])
        if timestamp_columns:
            frame = frame.with_columns(
                [
                    pl.col(column).str.to_datetime(time_zone="UTC")
                    for column in timestamp_columns
                ]
            )
        if filename == "hourly_panel.parquet":
            model_columns = [
                *BASE_GRID_CHANNELS,
                "carbon_intensity_g_per_kwh",
                "renewable_share",
                "fossil_generation_mwh",
            ]
            frame = frame.with_columns(
                [pl.col(column).cast(pl.Float32) for column in model_columns]
            )
        elif filename == "forecast_origins.parquet":
            frame = frame.with_columns(
                pl.col("energy_history").cast(pl.List(pl.List(pl.Float32))),
                pl.col("calendar_features").cast(pl.List(pl.List(pl.Float32))),
                pl.col("future_known").cast(pl.List(pl.List(pl.Float32))),
                pl.col("static_features").cast(pl.List(pl.Float32)),
                pl.col("carbon_target").cast(pl.List(pl.Float32)),
                pl.col("auxiliary_targets").cast(pl.List(pl.List(pl.Float32))),
            )
        frame.write_parquet(path, compression="zstd")
        paths_and_rows.append(
            {
                "path": filename,
                "rows": row_count,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )

    carbon_values = [
        row.carbon_intensity_g_per_kwh
        for row in panel_rows
        if row.carbon_intensity_g_per_kwh is not None
    ]
    coverage_values = [
        float(row["gross_to_net_generation_proxy"])
        for row in quality_rows
        if row["gross_to_net_generation_proxy"] is not None
    ]
    quality_report = output_dir / "label_quality_report.md"
    quality_report.write_text(
        "# V0 example label-quality report\n\n"
        "This is a real-source debug fixture, not a complete CAMPD coverage audit.\n\n"
        f"- BA: `{panel_rows[0].ba_code}`\n"
        f"- normalized hourly feature rows: `{len(panel_rows)}`\n"
        f"- rows with usable CAMPD labels: `{len(carbon_values)}`\n"
        f"- carbon-intensity min/mean/max (gCO2/kWh): "
        f"`{min(carbon_values):.3f}` / `{sum(carbon_values) / len(carbon_values):.3f}` / "
        f"`{max(carbon_values):.3f}`\n"
        f"- gross-CAMPD-load / EIA-generation proxy min/mean/max: "
        f"`{min(coverage_values):.3f}` / `{sum(coverage_values) / len(coverage_values):.3f}` / "
        f"`{max(coverage_values):.3f}`\n"
        f"- operating unit-hours missing CO2: "
        f"`{sum(int(row['operating_missing_co2_unit_hours']) for row in quality_rows)}`\n"
        "- coverage adjustment: `none`\n"
        "- primary label status: `campd_observed_partial`\n"
        "- interpretation: observed direct CAMPD emissions are not silently treated "
        "as total BA emissions.\n"
    )
    paths_and_rows.append(
        {
            "path": quality_report.name,
            "bytes": quality_report.stat().st_size,
            "sha256": sha256_file(quality_report),
        }
    )

    schema = {
        "model_tensor_dtype": "float32",
        "timestamp_dtype": "datetime[us, UTC]",
        "energy_history": [12, len(HISTORY_CHANNELS)],
        "energy_history_channels": HISTORY_CHANNELS,
        "calendar_features": [12, len(CALENDAR_CHANNELS)],
        "calendar_channels": CALENDAR_CHANNELS,
        "future_known": [24, 0],
        "future_known_channels": [],
        "static_features": [0],
        "static_feature_channels": [],
        "carbon_target": [24],
        "auxiliary_targets": [24, len(AUXILIARY_TARGET_CHANNELS)],
        "auxiliary_target_channels": AUXILIARY_TARGET_CHANNELS,
    }
    schema_path = output_dir / "schema.json"
    schema_path.write_text(json.dumps(schema, indent=2) + "\n")
    paths_and_rows.append(
        {
            "path": schema_path.name,
            "bytes": schema_path.stat().st_size,
            "sha256": sha256_file(schema_path),
        }
    )
    preview_path = output_dir / "sample_preview.json"
    preview_path.write_text(json.dumps(samples[0].to_dict(), indent=2) + "\n")
    paths_and_rows.append(
        {
            "path": preview_path.name,
            "bytes": preview_path.stat().st_size,
            "sha256": sha256_file(preview_path),
        }
    )
    return paths_and_rows


def source_metadata(
    *,
    name: str,
    url: str,
    params: Any,
    payload: bytes,
    rows: int | None = None,
) -> dict[str, Any]:
    output = {
        "name": name,
        "url": url,
        "source_parameters": params,
        "response_bytes": len(payload),
        "response_sha256": hashlib.sha256(payload).hexdigest(),
    }
    if rows is not None:
        output["response_rows"] = rows
    return output


def eia_timestamp(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H").replace(tzinfo=UTC)


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp must include a UTC offset: {value}")
    parsed = parsed.astimezone(UTC)
    if parsed.minute or parsed.second or parsed.microsecond:
        raise ValueError(f"timestamp must be hour-aligned: {value}")
    return parsed


def iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
