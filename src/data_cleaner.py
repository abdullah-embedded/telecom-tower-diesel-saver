"""Data cleaning, regex validation, and fuel anomaly detection for telecom tower logs.

Week 2 - Step 1 module for Project 8 (Telecom Tower Backup Power & Diesel Saver).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, IO

import numpy as np
import pandas as pd

DEFAULT_RAW_CSV = Path("data/raw/tower_logs_messy.csv")

REQUIRED_COLUMNS = (
    "timestamp",
    "tower_id",
    "grid_status",
    "battery_soc_pct",
    "solar_gen_kw",
    "fuel_tank_liters",
)

NUMERIC_COLUMNS = ("battery_soc_pct", "solar_gen_kw", "fuel_tank_liters")
VALID_GRID_STATUSES = {"ON", "OUTAGE"}

# Valid tower IDs look like "TWR-0101" (prefix "TWR-" + exactly 4 digits).
TOWER_ID_PATTERN = re.compile(r"^TWR-\d{4}$")

# Accept standard ISO-like timestamps such as "2026-10-01 00:00" (or with "/" or seconds).
TIMESTAMP_PATTERN = re.compile(
    r"^\d{4}[-/]\d{2}[-/]\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?$"
)


@dataclass
class CleaningResult:
    """Container for cleaned tower telemetry, anomalies, rejected rows, and health metrics."""

    cleaned_df: pd.DataFrame
    anomalies_df: pd.DataFrame
    rejected_df: pd.DataFrame
    health_stats: dict[str, Any]


def is_valid_tower_id(value: Any) -> bool:
    """Return True if value matches the standard TWR-XXXX format."""
    if value is None or pd.isna(value):
        return False
    return bool(TOWER_ID_PATTERN.fullmatch(str(value).strip()))


def is_valid_timestamp_format(value: Any) -> bool:
    """Return True if value matches an expected date/timestamp string format."""
    if value is None or pd.isna(value):
        return False
    return bool(TIMESTAMP_PATTERN.fullmatch(str(value).strip()))


def load_raw_tower_logs(source: str | Path | IO[Any] | pd.DataFrame) -> pd.DataFrame:
    """Load tower telemetry from a CSV path, file-like buffer, or DataFrame safely."""
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        try:
            if isinstance(source, (str, Path)):
                csv_path = Path(source)
                if not csv_path.exists():
                    raise FileNotFoundError(f"CSV file not found: {csv_path}")
                df = pd.read_csv(csv_path)
            else:
                if hasattr(source, "seek"):
                    source.seek(0)
                df = pd.read_csv(source)
        except FileNotFoundError:
            raise
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The provided CSV file is empty.") from exc
        except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
            raise ValueError(f"Failed to read CSV telemetry data: {exc}") from exc

    df.columns = [str(col).strip() for col in df.columns]
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing_cols)}")

    return df


def inspect_raw_dataset(source: str | Path | IO[Any] | pd.DataFrame = DEFAULT_RAW_CSV) -> dict[str, Any]:
    """Inspect raw CSV structure, nulls, duplicate rows, and regex validation counts."""
    df = load_raw_tower_logs(source)
    duplicate_count = int(df.duplicated(keep="first").sum())
    invalid_tower_mask = ~df["tower_id"].map(is_valid_tower_id)
    invalid_ts_format_mask = ~df["timestamp"].map(is_valid_timestamp_format)
    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
    unparseable_ts_mask = parsed_ts.isna()

    missing_by_col = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}

    return {
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "duplicate_rows": duplicate_count,
        "invalid_tower_ids": int(invalid_tower_mask.sum()),
        "invalid_timestamps": int((invalid_ts_format_mask | unparseable_ts_mask).sum()),
        "missing_by_column": missing_by_col,
        "total_missing_cells": int(sum(missing_by_col.values())),
    }


def _normalize_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace in string columns and standardize grid_status values."""
    normalized = df.copy()
    for col in ("timestamp", "tower_id", "grid_status"):
        normalized[col] = normalized[col].astype("string").str.strip()

    normalized["grid_status"] = normalized["grid_status"].str.upper()
    normalized["grid_status"] = normalized["grid_status"].where(
        normalized["grid_status"].isin(VALID_GRID_STATUSES), "UNKNOWN"
    )
    return normalized


def validate_and_filter_rows(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Remove duplicate rows and reject rows failing regex/timestamp validation."""
    working = _normalize_text_columns(df)
    total_rows_loaded = int(len(working))

    rejected_parts: list[pd.DataFrame] = []

    dup_mask = working.duplicated(keep="first")
    if dup_mask.any():
        dup_rows = working.loc[dup_mask].copy()
        dup_rows["rejection_reason"] = "DUPLICATE_ROW"
        rejected_parts.append(dup_rows)
    working = working.loc[~dup_mask].copy()

    valid_id_mask = working["tower_id"].map(is_valid_tower_id).astype(bool)
    if (~valid_id_mask).any():
        bad_id_rows = working.loc[~valid_id_mask].copy()
        bad_id_rows["rejection_reason"] = "INVALID_TOWER_ID_REGEX"
        rejected_parts.append(bad_id_rows)
    working = working.loc[valid_id_mask].copy()

    if working.empty:
        valid_ts_mask = pd.Series(False, index=working.index, dtype=bool)
        parsed_ts = pd.Series(pd.NaT, index=working.index, dtype="datetime64[ns]")
    else:
        valid_ts_regex = working["timestamp"].map(is_valid_timestamp_format).astype(bool)
        parsed_ts = pd.to_datetime(working["timestamp"], errors="coerce")
        valid_ts_mask = valid_ts_regex & parsed_ts.notna()
        if (~valid_ts_mask).any():
            bad_ts_rows = working.loc[~valid_ts_mask].copy()
            bad_ts_rows["rejection_reason"] = "INVALID_TIMESTAMP"
            rejected_parts.append(bad_ts_rows)

    working = working.loc[valid_ts_mask].copy()
    working["timestamp"] = parsed_ts.loc[valid_ts_mask]
    working = working.sort_values("timestamp").reset_index(drop=True)

    if rejected_parts:
        rejected_df = pd.concat(rejected_parts, ignore_index=True)
    else:
        rejected_df = pd.DataFrame(columns=[*REQUIRED_COLUMNS, "rejection_reason"])

    counts = {
        "total_rows_loaded": total_rows_loaded,
        "duplicates_removed": int(dup_mask.sum()),
        "invalid_tower_id_rows": int((~valid_id_mask).sum()),
        "invalid_timestamp_rows": int((~valid_ts_mask).sum()),
        "total_rejected_rows": int(len(rejected_df)),
    }
    return working, rejected_df, counts


def clean_numeric_and_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Coerce numeric sensor columns, bound physical impossible entries, and fill gaps."""
    cleaned = df.copy()
    if cleaned.empty:
        for col in NUMERIC_COLUMNS:
            cleaned[col] = pd.Series(dtype="float64")
        return cleaned, 0

    for col in NUMERIC_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Convert physically impossible negative readings or >100% SoC to NaN before imputation.
    cleaned.loc[
        (cleaned["battery_soc_pct"] < 0.0) | (cleaned["battery_soc_pct"] > 100.0),
        "battery_soc_pct",
    ] = np.nan
    cleaned.loc[cleaned["solar_gen_kw"] < 0.0, "solar_gen_kw"] = np.nan
    cleaned.loc[cleaned["fuel_tank_liters"] < 0.0, "fuel_tank_liters"] = np.nan

    missing_cells_before = int(cleaned[list(NUMERIC_COLUMNS)].isna().sum().sum())

    for col in NUMERIC_COLUMNS:
        if cleaned[col].notna().any():
            cleaned[col] = (
                cleaned[col]
                .interpolate(method="linear")
                .bfill()
                .ffill()
                .round(2)
            )
        else:
            cleaned[col] = 0.0

    cleaned["battery_soc_pct"] = cleaned["battery_soc_pct"].clip(0.0, 100.0).round(1)
    return cleaned, missing_cells_before


def _compute_mean_std(values: np.ndarray) -> tuple[float, float]:
    """Compute Mean and sample Standard Deviation safely using NumPy."""
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return 0.0, 0.0
    mean_val = float(np.mean(valid))
    std_val = float(np.std(valid, ddof=1)) if valid.size > 1 else 0.0
    return mean_val, std_val


def _compute_z_scores(
    values: np.ndarray,
    global_mean: float,
    global_std: float,
    small_sample_floor: float,
) -> np.ndarray:
    """Compute Z-scores using Leave-One-Out Mean/Std on small datasets (n < 25)."""
    n = values.size
    z_scores = np.zeros(n, dtype=float)
    valid_mask = ~np.isnan(values)
    valid_count = int(np.sum(valid_mask))

    if valid_count < 2:
        return z_scores

    if valid_count >= 25:
        if global_std > 0.0:
            z_scores[valid_mask] = (values[valid_mask] - global_mean) / global_std
        return z_scores

    # For small demo CSVs (< 25 rows), Leave-One-Out prevents a single outlier
    # from inflating Std enough to mask itself under Samuelson's bound.
    for idx in range(n):
        if not valid_mask[idx]:
            continue
        other_mask = valid_mask.copy()
        other_mask[idx] = False
        others = values[other_mask]
        if others.size < 2:
            continue
        other_mean = float(np.mean(others))
        other_std = max(float(np.std(others, ddof=1)), small_sample_floor)
        z_scores[idx] = (values[idx] - other_mean) / other_std

    return z_scores


def detect_fuel_anomalies(
    df: pd.DataFrame, z_threshold: float = 2.5
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int]]:
    """Detect fuel spikes and sudden drops using Mean and Standard Deviation.

    Stage 1 checks fuel tank level against global Mean +/- z_threshold * Std
    to catch extreme sensor spikes (e.g., 999.9 L).
    Stage 2 masks Stage 1 spikes before computing step-to-step fuel changes so
    extreme spikes do not inflate Std and hide sudden fuel drops/leaks.
    """
    result = df.copy()
    if result.empty:
        result["fuel_level_z_score"] = pd.Series(dtype="float64")
        result["fuel_change_liters"] = pd.Series(dtype="float64")
        result["fuel_change_z_score"] = pd.Series(dtype="float64")
        result["is_fuel_anomaly"] = pd.Series(dtype="bool")
        result["anomaly_type"] = pd.Series(dtype="str")
        result["anomaly_reason"] = pd.Series(dtype="str")
        result["fuel_tank_liters_repaired"] = pd.Series(dtype="float64")
        stats = {
            "fuel_anomalies_detected": 0,
            "fuel_level_mean": 0.0,
            "fuel_level_std": 0.0,
            "fuel_change_mean": 0.0,
            "fuel_change_std": 0.0,
            "z_threshold": float(z_threshold),
        }
        return result, result.copy(), stats

    fuel_values = result["fuel_tank_liters"].to_numpy(dtype=float)
    level_mean, level_std = _compute_mean_std(fuel_values)
    level_z = _compute_z_scores(
        fuel_values,
        global_mean=level_mean,
        global_std=level_std,
        small_sample_floor=5.0,
    )

    level_spike_mask = np.abs(level_z) > z_threshold

    # Mask extreme level spikes before calculating step-to-step fuel deltas.
    baseline_series = result["fuel_tank_liters"].mask(level_spike_mask)
    if baseline_series.notna().any():
        baseline_series = baseline_series.interpolate(method="linear").bfill().ffill()
    else:
        baseline_series = result["fuel_tank_liters"].copy()

    fuel_diff = baseline_series.diff()
    diff_values = fuel_diff.to_numpy(dtype=float)
    change_mean, change_std = _compute_mean_std(diff_values)
    change_z = _compute_z_scores(
        diff_values,
        global_mean=change_mean,
        global_std=change_std,
        small_sample_floor=2.0,
    )

    anomaly_types = np.full(len(result), "NORMAL", dtype=object)
    anomaly_reasons = np.full(len(result), "", dtype=object)

    for idx in range(len(result)):
        if level_spike_mask[idx]:
            anomaly_types[idx] = "SENSOR_SPIKE"
            anomaly_reasons[idx] = (
                f"Fuel level {fuel_values[idx]:.2f} L exceeds Mean +/- {z_threshold} Std "
                f"(z={level_z[idx]:+.2f})"
            )
            continue

        if idx > 0 and change_z[idx] < -z_threshold:
            anomaly_types[idx] = "ABNORMAL_FUEL_DROP"
            anomaly_reasons[idx] = (
                f"Sudden fuel drop of {diff_values[idx]:.2f} L exceeds Mean +/- "
                f"{z_threshold} Std (z={change_z[idx]:+.2f})"
            )
            continue

        if idx > 0 and change_z[idx] > z_threshold:
            # Do not flag the recovery row immediately following a single-point drop.
            prev_was_drop = anomaly_types[idx - 1] == "ABNORMAL_FUEL_DROP"
            recovered_to_prior = (
                idx >= 2
                and abs(fuel_values[idx] - fuel_values[idx - 2])
                <= max(5.0, 2.0 * abs(change_mean) + change_std)
            )
            if not (prev_was_drop and recovered_to_prior):
                anomaly_types[idx] = "ABNORMAL_FUEL_SURGE"
                anomaly_reasons[idx] = (
                    f"Sudden fuel rise of +{diff_values[idx]:.2f} L exceeds Mean +/- "
                    f"{z_threshold} Std (z={change_z[idx]:+.2f})"
                )

    is_anomaly = anomaly_types != "NORMAL"
    reported_change = fuel_diff.copy()
    spike_indices = np.flatnonzero(level_spike_mask)
    for idx in spike_indices:
        if idx > 0:
            reported_change.iloc[idx] = fuel_values[idx] - baseline_series.iloc[idx - 1]

    result["fuel_level_z_score"] = np.round(level_z, 2)
    result["fuel_change_liters"] = np.round(reported_change.fillna(0.0), 2)
    result["fuel_change_z_score"] = np.round(change_z, 2)
    result["is_fuel_anomaly"] = is_anomaly
    result["anomaly_type"] = anomaly_types
    result["anomaly_reason"] = anomaly_reasons

    # Provide an interpolated fuel series with anomalies repaired for downstream math.
    repaired_fuel = result["fuel_tank_liters"].mask(is_anomaly)
    if repaired_fuel.notna().any():
        repaired_fuel = repaired_fuel.interpolate(method="linear").bfill().ffill()
    else:
        repaired_fuel = result["fuel_tank_liters"].copy()
    result["fuel_tank_liters_repaired"] = repaired_fuel.round(2)

    anomalies_df = result.loc[is_anomaly].copy().reset_index(drop=True)
    stats = {
        "fuel_anomalies_detected": int(is_anomaly.sum()),
        "fuel_level_mean": round(level_mean, 2),
        "fuel_level_std": round(level_std, 2),
        "fuel_change_mean": round(change_mean, 2),
        "fuel_change_std": round(change_std, 2),
        "z_threshold": float(z_threshold),
    }
    return result, anomalies_df, stats


def clean_tower_logs(
    source: str | Path | IO[Any] | pd.DataFrame = DEFAULT_RAW_CSV,
    z_threshold: float = 2.5,
    save_cleaned_path: str | Path | None = None,
) -> CleaningResult:
    """Run the full cleaning, regex validation, and fuel anomaly detection pipeline."""
    if z_threshold <= 0:
        raise ValueError("z_threshold must be greater than 0.")

    raw_df = load_raw_tower_logs(source)
    filtered_df, rejected_df, filter_counts = validate_and_filter_rows(raw_df)
    numeric_clean_df, missing_cells_filled = clean_numeric_and_missing(filtered_df)
    cleaned_df, anomalies_df, anomaly_stats = detect_fuel_anomalies(
        numeric_clean_df, z_threshold=z_threshold
    )

    health_stats: dict[str, Any] = {
        **filter_counts,
        "missing_cells_filled": missing_cells_filled,
        "clean_rows_remaining": int(len(cleaned_df)),
        **anomaly_stats,
    }

    if save_cleaned_path is not None:
        out_path = Path(save_cleaned_path)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cleaned_df.to_csv(out_path, index=False)
        except OSError as exc:
            raise ValueError(f"Failed to save cleaned CSV to {out_path}: {exc}") from exc

    return CleaningResult(
        cleaned_df=cleaned_df,
        anomalies_df=anomalies_df,
        rejected_df=rejected_df,
        health_stats=health_stats,
    )


def _print_inspection_report(csv_path: Path = DEFAULT_RAW_CSV) -> None:
    """Inspect the raw dataset and display cleaning + anomaly detection results."""
    print("=" * 68)
    print("TELECOM TOWER DIESEL SAVER - DATA INSPECTION & CLEANING REPORT")
    print("=" * 68)

    try:
        raw_summary = inspect_raw_dataset(csv_path)
        result = clean_tower_logs(csv_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error processing telemetry data: {exc}")
        return

    print(f"Source File            : {csv_path}")
    print(f"Raw Rows Loaded        : {raw_summary['total_rows']}")
    print(f"Columns                : {', '.join(raw_summary['columns'])}")
    print(f"Missing Cells (Raw)    : {raw_summary['missing_by_column']}")

    stats = result.health_stats
    print("\n--- Data Health Summary ---")
    print(f"Duplicates Removed     : {stats['duplicates_removed']}")
    print(f"Invalid Tower IDs (re) : {stats['invalid_tower_id_rows']}")
    print(f"Invalid Timestamps     : {stats['invalid_timestamp_rows']}")
    print(f"Missing Cells Filled   : {stats['missing_cells_filled']}")
    print(f"Clean Rows Remaining   : {stats['clean_rows_remaining']}")

    print("\n--- Statistical Bounds (Mean & Std) ---")
    print(
        f"Fuel Level Mean / Std  : {stats['fuel_level_mean']:.2f} L / "
        f"{stats['fuel_level_std']:.2f} L (z > {stats['z_threshold']})"
    )
    print(
        f"Fuel Change Mean / Std : {stats['fuel_change_mean']:.2f} L / "
        f"{stats['fuel_change_std']:.2f} L (|z| > {stats['z_threshold']})"
    )
    print(f"Fuel Anomalies Flagged : {stats['fuel_anomalies_detected']}")

    if not result.rejected_df.empty:
        print("\n--- Rejected Rows ---")
        print(
            result.rejected_df[
                ["timestamp", "tower_id", "fuel_tank_liters", "rejection_reason"]
            ].to_string(index=False)
        )

    if not result.anomalies_df.empty:
        print("\n--- Detected Fuel Anomalies ---")
        print(
            result.anomalies_df[
                [
                    "timestamp",
                    "tower_id",
                    "fuel_tank_liters",
                    "fuel_change_liters",
                    "anomaly_type",
                    "anomaly_reason",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    _print_inspection_report(DEFAULT_RAW_CSV)
