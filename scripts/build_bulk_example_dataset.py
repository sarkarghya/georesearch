#!/usr/bin/env python3
"""Build an ERCO debug shard from frozen bulk source files.

Unlike ``build_example_dataset.py``, this builder never retrieves CAMPD rows from
the CAMPD streaming service.  It reads the EPA state-level hourly bulk CSV that
has already been downloaded locally, reduces it to the eGRID-mapped ERCO plants,
and feeds the existing panel/sample contract.

The EIA-930 inputs and eGRID workbook are also local frozen files. This script
does not perform HTTP requests of any kind; acquisition and transformation are
separate steps.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
from build_example_dataset import (
    FUEL_TYPES,
    build_hourly_panel,
    hourly_row_from_mapping,
    iso,
    parse_utc,
    read_egrid_crosswalk,
    sha256_file,
    write_outputs,
)

from olmoearth_carbon.data import build_all_forecast_samples

EPA_BULK_PAGE_URL = "https://campd.epa.gov/data/bulk-data-files"
EPA_EGRID_URL = (
    "https://www.epa.gov/system/files/documents/2025-06/egrid2023_data_rev2.xlsx"
)
EPA_CAMPD_BULK_PATH = "emissions/hourly/state/emissions-hourly-2023-tx.csv"
EIA_BALANCE_URL = (
    "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/"
    "EIA930_BALANCE_2023_Jan_Jun.csv"
)
EIA_INTERCHANGE_URL = (
    "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/"
    "EIA930_INTERCHANGE_2023_Jan_Jun.csv"
)

CAMPD_COLUMNS = {
    "State": "stateCode",
    "Facility ID": "facilityId",
    "Date": "date",
    "Hour": "hour",
    "Operating Time": "opTime",
    "Gross Load (MW)": "grossLoad",
    "CO2 Mass (short tons)": "co2Mass",
}

EIA_FUEL_COLUMNS = {
    "COL": (
        "Net Generation (MW) from Coal (Adjusted)",
        "Net Generation (MW) from Coal",
        "Net Generation (MW) from Coal (Imputed)",
    ),
    "NG": (
        "Net Generation (MW) from Natural Gas (Adjusted)",
        "Net Generation (MW) from Natural Gas",
        "Net Generation (MW) from Natural Gas (Imputed)",
    ),
    "NUC": (
        "Net Generation (MW) from Nuclear (Adjusted)",
        "Net Generation (MW) from Nuclear",
        "Net Generation (MW) from Nuclear (Imputed)",
    ),
    "WAT": (
        "Net Generation (MW) from Hydropower and Pumped Storage (Adjusted)",
        "Net Generation (MW) from Hydropower and Pumped Storage",
        "Net Generation (MW) from Hydropower and Pumped Storage (Imputed)",
    ),
    "WND": (
        "Net Generation (MW) from Wind (Adjusted)",
        "Net Generation (MW) from Wind",
        "Net Generation (MW) from Wind (Imputed)",
    ),
    "SUN": (
        "Net Generation (MW) from Solar (Adjusted)",
        "Net Generation (MW) from Solar",
        "Net Generation (MW) from Solar (Imputed)",
    ),
    "OIL": (
        "Net Generation (MW) from All Petroleum Products (Adjusted)",
        "Net Generation (MW) from All Petroleum Products",
        "Net Generation (MW) from All Petroleum Products (Imputed)",
    ),
}

EIA_REQUIRED_COLUMNS = {
    "Balancing Authority",
    "UTC Time at End of Hour",
    "Demand Forecast (MW)",
    "Demand (MW)",
    "Demand (MW) (Adjusted)",
    "Demand (MW) (Imputed)",
    "Net Generation (MW)",
    "Net Generation (MW) (Adjusted)",
    "Net Generation (MW) (Imputed)",
    "Total Interchange (MW)",
    "Total Interchange (MW) (Adjusted)",
    "Total Interchange (MW) (Imputed)",
}
for _fuel_columns in EIA_FUEL_COLUMNS.values():
    EIA_REQUIRED_COLUMNS.update(_fuel_columns)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ba", default="ERCO")
    # EIA-930's 2023 half-year file starts on the first local ERCO hour:
    # 2023-01-01 01:00 CST, which is 06:00 UTC at the beginning of the hour.
    parser.add_argument("--start", default="2023-01-01T06:00:00Z")
    parser.add_argument("--end", default="2023-01-12T06:00:00Z")
    parser.add_argument("--site-id", default="erco-dallas-reference")
    parser.add_argument("--site-latitude", type=float, default=32.7767)
    parser.add_argument("--site-longitude", type=float, default=-96.7970)
    parser.add_argument("--stride-hours", type=int, default=1)
    parser.add_argument(
        "--raw-dir", type=Path, default=Path("data/raw/v0_erco_2023_01")
    )
    parser.add_argument(
        "--campd-file",
        type=Path,
        help="Local EPA CAMPD hourly bulk CSV; defaults to --raw-dir/emissions-hourly-2023-tx.csv.",
    )
    parser.add_argument(
        "--eia-balance",
        type=Path,
        help="Local EIA-930 balance bulk CSV; defaults to --raw-dir/EIA930_BALANCE_2023_Jan_Jun.csv.",
    )
    parser.add_argument(
        "--eia-interchange",
        type=Path,
        help="Local EIA-930 interchange bulk CSV; defaults to --raw-dir/EIA930_INTERCHANGE_2023_Jan_Jun.csv.",
    )
    parser.add_argument(
        "--egrid",
        type=Path,
        help="Local eGRID workbook; defaults to --raw-dir/egrid2023_data_rev2.xlsx.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/examples/v0_erco_2023_01")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = parse_utc(args.start)
    end = parse_utc(args.end)
    if end <= start:
        raise ValueError("--end must be later than --start")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    campd_path = args.campd_file or args.raw_dir / "emissions-hourly-2023-tx.csv"
    balance_path = args.eia_balance or args.raw_dir / "EIA930_BALANCE_2023_Jan_Jun.csv"
    interchange_path = (
        args.eia_interchange or args.raw_dir / "EIA930_INTERCHANGE_2023_Jan_Jun.csv"
    )
    egrid_path = args.egrid or args.raw_dir / "egrid2023_data_rev2.xlsx"
    for path, description in (
        (campd_path, "EPA CAMPD bulk CSV"),
        (balance_path, "EIA-930 balance bulk CSV"),
        (interchange_path, "EIA-930 interchange bulk CSV"),
        (egrid_path, "EPA eGRID workbook"),
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"{description} not found at {path}; download the frozen bulk file "
                "before running this builder"
            )

    retrieved_at = datetime.now(UTC)
    source_records: list[dict[str, Any]] = []
    source_records.append(
        local_source_metadata(
            "EPA eGRID 2023 revision 2", egrid_path, url=EPA_EGRID_URL
        )
    )

    crosswalk = read_egrid_crosswalk(egrid_path, args.ba)
    if not crosswalk:
        raise RuntimeError(f"eGRID has no CAMPD plants mapped to {args.ba}")
    facility_ids = {int(row["facility_id"]) for row in crosswalk}

    region_rows, fuel_rows, balance_counts = read_eia_balance_bulk(
        balance_path, ba=args.ba, start=start, end=end
    )
    interchange_rows, interchange_counts = read_eia_interchange_bulk(
        interchange_path, ba=args.ba, start=start, end=end
    )
    campd_rows, campd_counts = read_campd_bulk(
        campd_path, facility_ids=facility_ids, start=start, end=end
    )

    source_records.extend(
        [
            local_source_metadata(
                "EIA-930 balance six-month bulk CSV",
                balance_path,
                url=EIA_BALANCE_URL,
                extra=balance_counts,
            ),
            local_source_metadata(
                "EIA-930 interchange six-month bulk CSV",
                interchange_path,
                url=EIA_INTERCHANGE_URL,
                extra=interchange_counts,
            ),
            local_source_metadata(
                "EPA CAMPD apportioned hourly state bulk CSV",
                campd_path,
                url=EPA_BULK_PAGE_URL,
                extra={**campd_counts, "bulk_file_path": EPA_CAMPD_BULK_PATH},
            ),
        ]
    )

    panel_dicts, quality_rows = build_hourly_panel(
        ba=args.ba,
        start=start,
        end=end,
        region_rows=region_rows,
        fuel_rows=fuel_rows,
        interchange_rows=interchange_rows,
        campd_rows=campd_rows,
        facility_ids=facility_ids,
    )
    panel_rows = [hourly_row_from_mapping(row) for row in panel_dicts]
    if not panel_rows:
        raise RuntimeError("no complete hourly panel rows were produced")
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
        "artifact_status": "real-source ERCO bulk debug shard; not a data-readiness-gate dataset",
        "ba_code": args.ba,
        "site": {
            "site_id": args.site_id,
            "latitude": args.site_latitude,
            "longitude": args.site_longitude,
            "role": "representative BA point; not a claimed production data center",
        },
        "coverage_utc": {
            "start": iso(panel_rows[0].observation_time_utc),
            "end_exclusive": iso(
                panel_rows[-1].observation_time_utc + timedelta(hours=1)
            ),
            "requested_start": iso(start),
            "requested_end_exclusive": iso(end),
        },
        "retrieved_at_utc": iso(retrieved_at),
        "source_queries": source_records,
        "acquisition": {
            "campd_ingestion": "local EPA state-level bulk CSV",
            "campd_streaming_api_used": False,
            "campd_bulk_page": EPA_BULK_PAGE_URL,
            "eia930_ingestion": "local EIA six-month bulk CSVs",
            "network_requests_during_build": 0,
            "offline_transform_only": True,
            "raw_files_preserved": True,
        },
        "bulk_column_mapping": {
            "campd": CAMPD_COLUMNS,
            "campd_units": {
                "Operating Time": "hours",
                "Gross Load (MW)": "MW per reported hour; retained numerically as MWh for a one-hour interval",
                "CO2 Mass (short tons)": "short tons per reported hour",
            },
            "eia930": {
                "UTC Time at End of Hour": "subtract one hour to match observation_time_utc hour-start contract",
                "MW fields": "hourly MW values retained numerically as MWh",
                "blank_generation_fuel_fields": "zero; blank denotes no reported generation for that fuel in this bulk product",
            },
        },
        "assumptions": {
            "campd_time": "operating date/hour interpreted in fixed local standard time",
            "campd_state_offsets_hours": {"TX": -6},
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
            "campd_bulk_rows_selected": campd_counts["selected_rows"],
            "eia_balance_rows_selected": balance_counts["selected_rows"],
            "eia_interchange_rows_selected": interchange_counts["selected_rows"],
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


def read_campd_bulk(
    path: Path, *, facility_ids: set[int], start: datetime, end: datetime
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Read only the mapped facilities and requested dates from the local CSV."""

    start_date = (start.date() - timedelta(days=1)).isoformat()
    end_date = end.date().isoformat()
    schema_overrides = {
        "State": pl.String,
        "Facility ID": pl.Int64,
        "Date": pl.String,
        "Hour": pl.Int64,
        "Operating Time": pl.Float64,
        "Gross Load (MW)": pl.Float64,
        "CO2 Mass (short tons)": pl.Float64,
    }
    frame = (
        pl.scan_csv(
            path,
            has_header=True,
            infer_schema_length=1000,
            schema_overrides=schema_overrides,
            null_values=[""],
            try_parse_dates=False,
        )
        .select(list(CAMPD_COLUMNS))
        .rename(CAMPD_COLUMNS)
        .filter(pl.col("facilityId").is_in(sorted(facility_ids)))
        .filter(
            (pl.col("date") >= pl.lit(start_date))
            & (pl.col("date") <= pl.lit(end_date))
        )
        .collect()
    )
    rows = frame.to_dicts()
    return rows, {
        "selected_rows": len(rows),
        "selected_facilities": frame.get_column("facilityId").n_unique(),
    }


def read_eia_balance_bulk(
    path: Path, *, ba: str, start: datetime, end: datetime
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Convert EIA's wide balance CSV into the existing API-shaped rows."""

    region_rows: list[dict[str, Any]] = []
    fuel_rows: list[dict[str, Any]] = []
    selected_rows = 0
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing_columns = EIA_REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"{path} is missing EIA-930 columns: {sorted(missing_columns)}"
            )
        for row in reader:
            if row["Balancing Authority"] != ba:
                continue
            timestamp = eia_bulk_timestamp(row["UTC Time at End of Hour"])
            if not start <= timestamp < end:
                continue
            selected_rows += 1
            region_values = {
                "D": first_number(
                    row,
                    "Demand (MW) (Adjusted)",
                    "Demand (MW)",
                    "Demand (MW) (Imputed)",
                ),
                "DF": first_number(row, "Demand Forecast (MW)"),
                "NG": first_number(
                    row,
                    "Net Generation (MW) (Adjusted)",
                    "Net Generation (MW)",
                    "Net Generation (MW) (Imputed)",
                ),
                "TI": first_number(
                    row,
                    "Total Interchange (MW) (Adjusted)",
                    "Total Interchange (MW)",
                    "Total Interchange (MW) (Imputed)",
                ),
            }
            for type_code, value in region_values.items():
                if value is not None and math.isfinite(value):
                    region_rows.append(
                        {
                            "period": eia_period(timestamp),
                            "type": type_code,
                            "value": value,
                        }
                    )
            for fuel_code in FUEL_TYPES:
                value = first_number(row, *EIA_FUEL_COLUMNS[fuel_code])
                fuel_rows.append(
                    {
                        "period": eia_period(timestamp),
                        "fueltype": fuel_code,
                        "value": value if value is not None else 0.0,
                    }
                )
    return region_rows, fuel_rows, {"selected_rows": selected_rows}


def read_eia_interchange_bulk(
    path: Path, *, ba: str, start: datetime, end: datetime
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    selected_rows = 0
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {
            "Balancing Authority",
            "UTC Time at End of Hour",
            "Interchange (MW)",
        }
        missing_columns = required - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"{path} is missing EIA-930 columns: {sorted(missing_columns)}"
            )
        for row in reader:
            if row["Balancing Authority"] != ba:
                continue
            timestamp = eia_bulk_timestamp(row["UTC Time at End of Hour"])
            if not start <= timestamp < end:
                continue
            value = first_number(row, "Interchange (MW)")
            if value is None or not math.isfinite(value):
                continue
            selected_rows += 1
            rows.append({"period": eia_period(timestamp), "value": value})
    return rows, {"selected_rows": selected_rows}


def eia_bulk_timestamp(value: str) -> datetime:
    return datetime.strptime(value, "%m/%d/%Y %I:%M:%S %p").replace(
        tzinfo=UTC
    ) - timedelta(hours=1)


def eia_period(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H")


def first_number(row: dict[str, str], *columns: str) -> float | None:
    for column in columns:
        value = row.get(column, "")
        if value is None or not value.strip():
            continue
        parsed = float(value.replace(",", ""))
        if math.isfinite(parsed):
            return parsed
    return None


def local_source_metadata(
    name: str,
    path: Path,
    *,
    url: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output: dict[str, Any] = {
        "name": name,
        "url": url,
        "local_path": str(path),
        "local_bytes": path.stat().st_size,
        "local_sha256": sha256_file(path),
    }
    if extra:
        output.update(extra)
    return output


if __name__ == "__main__":
    main()
