"""Live Open-Meteo weather & solar irradiance fetcher with offline cache fallback.

Week 2 - Step 2 module for Project 8 (Telecom Tower Backup Power & Diesel Saver).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

DEFAULT_CACHE_DIR = Path("data/cache")
DEFAULT_JSON_CACHE = DEFAULT_CACHE_DIR / "weather_cache.json"
DEFAULT_CSV_CACHE = DEFAULT_CACHE_DIR / "weather_cache.csv"

SITE_PRESETS: dict[str, tuple[float, float]] = {
    "Bahawalpur": (29.3956, 71.6836),
    "Multan": (30.1575, 71.5249),
    "Lahore": (31.5204, 74.3587),
    "Islamabad": (33.6844, 73.0479),
    "Karachi": (24.8607, 67.0011),
    "Quetta": (30.1798, 66.9750),
}

DEFAULT_SITE = "Bahawalpur"
WEATHER_COLUMNS = ("timestamp", "temperature_2m_c", "shortwave_radiation_wm2")


@dataclass
class WeatherResult:
    """Container for hourly weather/solar data, source status, and summary metrics."""

    weather_df: pd.DataFrame
    source: str
    is_live: bool
    location_name: str
    latitude: float
    longitude: float
    fetched_at: str
    summary: dict[str, Any]
    error_message: str | None = None


def _build_weather_dataframe(
    times: list[Any],
    temps: list[Any],
    radiation: list[Any],
) -> pd.DataFrame:
    """Validate and clean hourly weather lists into a sorted Pandas DataFrame."""
    if not times or not (len(times) == len(temps) == len(radiation)):
        raise ValueError("Weather payload contains empty or mismatched hourly arrays.")

    df = pd.DataFrame(
        {
            "timestamp": times,
            "temperature_2m_c": temps,
            "shortwave_radiation_wm2": radiation,
        }
    )

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if df.empty:
        raise ValueError("Weather payload contains no valid timestamps.")

    df["temperature_2m_c"] = pd.to_numeric(df["temperature_2m_c"], errors="coerce")
    df["shortwave_radiation_wm2"] = pd.to_numeric(
        df["shortwave_radiation_wm2"], errors="coerce"
    )
    df.loc[df["shortwave_radiation_wm2"] < 0.0, "shortwave_radiation_wm2"] = np.nan

    for col in ("temperature_2m_c", "shortwave_radiation_wm2"):
        if df[col].notna().any():
            df[col] = df[col].interpolate(method="linear").bfill().ffill().round(2)
        else:
            df[col] = 0.0

    return df


def compute_weather_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute NumPy summary statistics and solar peak sun hours from hourly data."""
    if df.empty:
        return {
            "hours_count": 0,
            "avg_temp_c": 0.0,
            "max_temp_c": 0.0,
            "min_temp_c": 0.0,
            "mean_irradiance_wm2": 0.0,
            "peak_irradiance_wm2": 0.0,
            "total_solar_kwh_m2": 0.0,
            "avg_daily_peak_sun_hours": 0.0,
        }

    temps = df["temperature_2m_c"].to_numpy(dtype=float)
    irrad = df["shortwave_radiation_wm2"].to_numpy(dtype=float)

    # 1 Peak Sun Hour (PSH) = 1 kWh/m2 = 1000 W/m2 averaged over 1 hour.
    total_kwh_m2 = float(np.sum(irrad) / 1000.0)
    num_days = max(1.0, len(df) / 24.0)

    return {
        "hours_count": int(len(df)),
        "avg_temp_c": round(float(np.mean(temps)), 2),
        "max_temp_c": round(float(np.max(temps)), 2),
        "min_temp_c": round(float(np.min(temps)), 2),
        "mean_irradiance_wm2": round(float(np.mean(irrad)), 2),
        "peak_irradiance_wm2": round(float(np.max(irrad)), 2),
        "total_solar_kwh_m2": round(total_kwh_m2, 2),
        "avg_daily_peak_sun_hours": round(total_kwh_m2 / num_days, 2),
    }


def save_weather_cache(
    df: pd.DataFrame,
    location_name: str,
    latitude: float,
    longitude: float,
    fetched_at: str,
    json_path: str | Path = DEFAULT_JSON_CACHE,
    csv_path: str | Path = DEFAULT_CSV_CACHE,
) -> None:
    """Save cleaned hourly weather data to both local JSON and CSV backup files."""
    json_file = Path(json_path)
    csv_file = Path(csv_path)

    try:
        json_file.parent.mkdir(parents=True, exist_ok=True)
        csv_file.parent.mkdir(parents=True, exist_ok=True)

        export_df = df.copy()
        export_df["timestamp"] = export_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
        export_df.to_csv(csv_file, index=False)

        payload = {
            "metadata": {
                "location_name": location_name,
                "latitude": float(latitude),
                "longitude": float(longitude),
                "fetched_at": fetched_at,
                "source": "Open-Meteo Forecast API",
            },
            "hourly": {
                "time": export_df["timestamp"].tolist(),
                "temperature_2m": export_df["temperature_2m_c"].tolist(),
                "shortwave_radiation": export_df["shortwave_radiation_wm2"].tolist(),
            },
        }
        json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Failed to save weather backup files: {exc}") from exc


def load_json_weather_cache(json_path: str | Path = DEFAULT_JSON_CACHE) -> WeatherResult:
    """Load and validate cached weather data from a local JSON backup file."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"JSON cache file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    payload = json.loads(raw_text)

    meta = payload.get("metadata", {})
    hourly = payload.get("hourly", {})
    df = _build_weather_dataframe(
        times=hourly.get("time", []),
        temps=hourly.get("temperature_2m", []),
        radiation=hourly.get("shortwave_radiation", []),
    )

    location_name = str(meta.get("location_name", DEFAULT_SITE))
    latitude = float(meta.get("latitude", SITE_PRESETS[DEFAULT_SITE][0]))
    longitude = float(meta.get("longitude", SITE_PRESETS[DEFAULT_SITE][1]))
    fetched_at = str(meta.get("fetched_at", "Unknown"))

    return WeatherResult(
        weather_df=df,
        source="Offline Cache (JSON)",
        is_live=False,
        location_name=location_name,
        latitude=latitude,
        longitude=longitude,
        fetched_at=fetched_at,
        summary=compute_weather_summary(df),
    )


def load_csv_weather_cache(
    csv_path: str | Path = DEFAULT_CSV_CACHE,
    location_name: str = DEFAULT_SITE,
    latitude: float = SITE_PRESETS[DEFAULT_SITE][0],
    longitude: float = SITE_PRESETS[DEFAULT_SITE][1],
) -> WeatherResult:
    """Load and validate cached weather data from a local CSV backup file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV cache file not found: {path}")

    df_raw = pd.read_csv(path)
    missing_cols = [col for col in WEATHER_COLUMNS if col not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"CSV cache missing columns: {', '.join(missing_cols)}")

    df = _build_weather_dataframe(
        times=df_raw["timestamp"].tolist(),
        temps=df_raw["temperature_2m_c"].tolist(),
        radiation=df_raw["shortwave_radiation_wm2"].tolist(),
    )
    mtime_iso = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M UTC"
    )

    return WeatherResult(
        weather_df=df,
        source="Offline Cache (CSV)",
        is_live=False,
        location_name=location_name,
        latitude=latitude,
        longitude=longitude,
        fetched_at=mtime_iso,
        summary=compute_weather_summary(df),
    )


def _builtin_fallback_weather(
    location_name: str,
    latitude: float,
    longitude: float,
    error_reason: str,
) -> WeatherResult:
    """Return a deterministic 24-hour baseline profile if both API and caches fail."""
    base_day = datetime.now().strftime("%Y-%m-%d")
    hours = [f"{base_day} {hour:02d}:00" for hour in range(24)]
    temps = [
        21.0, 20.2, 19.5, 19.0, 18.8, 19.2,
        21.0, 23.8, 27.0, 30.1, 32.8, 34.9,
        36.2, 37.0, 37.1, 36.4, 34.8, 32.5,
        29.8, 27.6, 25.8, 24.4, 23.1, 22.0,
    ]
    radiation = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        35.0, 180.0, 390.0, 590.0, 740.0, 830.0,
        860.0, 820.0, 720.0, 560.0, 350.0, 140.0,
        15.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    df = _build_weather_dataframe(hours, temps, radiation)
    return WeatherResult(
        weather_df=df,
        source="Built-in Offline Fallback",
        is_live=False,
        location_name=location_name,
        latitude=latitude,
        longitude=longitude,
        fetched_at="Static Fallback Profile",
        summary=compute_weather_summary(df),
        error_message=error_reason,
    )


def fetch_weather_data(
    location_name: str = DEFAULT_SITE,
    latitude: float | None = None,
    longitude: float | None = None,
    forecast_days: int = 1,
    timeout_seconds: int = 12,
    api_url: str = OPEN_METEO_URL,
    json_cache_path: str | Path = DEFAULT_JSON_CACHE,
    csv_cache_path: str | Path = DEFAULT_CSV_CACHE,
    force_offline: bool = False,
) -> WeatherResult:
    """Fetch live Open-Meteo hourly weather/solar data with automatic offline fallback.

    On success, saves local JSON and CSV backups so offline runs work seamlessly.
    On failure (or when force_offline=True), falls back cleanly to JSON cache,
    then CSV cache, and finally a built-in fallback profile without crashing.
    """
    if latitude is None or longitude is None:
        preset_lat, preset_lon = SITE_PRESETS.get(location_name, SITE_PRESETS[DEFAULT_SITE])
        latitude = preset_lat if latitude is None else latitude
        longitude = preset_lon if longitude is None else longitude

    days = max(1, min(int(forecast_days), 16))
    live_error: str | None = None

    if not force_offline:
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": "temperature_2m,shortwave_radiation",
            "forecast_days": days,
            "timezone": "auto",
        }
        try:
            response = requests.get(api_url, params=params, timeout=timeout_seconds)
            response.raise_for_status()
            payload = response.json()
            hourly = payload.get("hourly", {})
            df = _build_weather_dataframe(
                times=hourly.get("time", []),
                temps=hourly.get("temperature_2m", []),
                radiation=hourly.get("shortwave_radiation", []),
            )
            fetched_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            save_weather_cache(
                df=df,
                location_name=location_name,
                latitude=latitude,
                longitude=longitude,
                fetched_at=fetched_at,
                json_path=json_cache_path,
                csv_path=csv_cache_path,
            )
            return WeatherResult(
                weather_df=df,
                source="Live API (Open-Meteo)",
                is_live=True,
                location_name=location_name,
                latitude=float(latitude),
                longitude=float(longitude),
                fetched_at=fetched_at,
                summary=compute_weather_summary(df),
            )
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            TypeError,
            json.JSONDecodeError,
        ) as exc:
            live_error = f"Live API unavailable ({type(exc).__name__}: {exc})"
    else:
        live_error = "Offline mode enabled (force_offline=True)"

    # Fallback 1: Local JSON backup
    try:
        cached = load_json_weather_cache(json_cache_path)
        if cached.location_name != location_name:
            cached.error_message = (
                f"{live_error}; showing cached data from {cached.location_name}"
            )
        else:
            cached.error_message = live_error
        return cached
    except (
        FileNotFoundError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        json.JSONDecodeError,
    ) as json_exc:
        json_err = f"JSON cache unavailable ({type(json_exc).__name__}: {json_exc})"

    # Fallback 2: Local CSV backup
    try:
        cached_csv = load_csv_weather_cache(
            csv_path=csv_cache_path,
            location_name=location_name,
            latitude=float(latitude),
            longitude=float(longitude),
        )
        cached_csv.error_message = f"{live_error}; {json_err}"
        return cached_csv
    except (
        FileNotFoundError,
        OSError,
        ValueError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as csv_exc:
        combined_err = (
            f"{live_error}; {json_err}; "
            f"CSV cache unavailable ({type(csv_exc).__name__}: {csv_exc})"
        )

    # Fallback 3: Built-in deterministic profile
    return _builtin_fallback_weather(
        location_name=location_name,
        latitude=float(latitude),
        longitude=float(longitude),
        error_reason=combined_err,
    )


def _print_weather_report() -> None:
    """Test live Open-Meteo fetch, cache generation, and offline fallback verification."""
    print("=" * 68)
    print("TELECOM TOWER DIESEL SAVER - WEATHER & SOLAR API REPORT")
    print("=" * 68)

    live_res = fetch_weather_data(location_name=DEFAULT_SITE, forecast_days=1)
    print(f"Data Source            : {live_res.source}")
    print(
        f"Site / Coordinates     : {live_res.location_name} "
        f"({live_res.latitude}, {live_res.longitude})"
    )
    print(f"Fetched At             : {live_res.fetched_at}")
    if live_res.error_message:
        print(f"Fallback Notice        : {live_res.error_message}")

    summary = live_res.summary
    print("\n--- Hourly Solar & Temperature Summary ---")
    print(f"Hours Loaded           : {summary['hours_count']}")
    print(
        f"Temp Min / Avg / Max   : {summary['min_temp_c']} C / "
        f"{summary['avg_temp_c']} C / {summary['max_temp_c']} C"
    )
    print(
        f"Solar Mean / Peak      : {summary['mean_irradiance_wm2']} W/m2 / "
        f"{summary['peak_irradiance_wm2']} W/m2"
    )
    print(f"Daily Peak Sun Hours   : {summary['avg_daily_peak_sun_hours']} PSH")

    print("\n--- Sample Hourly Preview (First 6 Rows) ---")
    print(live_res.weather_df.head(6).to_string(index=False))

    offline_res = fetch_weather_data(
        location_name=DEFAULT_SITE, forecast_days=1, force_offline=True
    )
    print("\n--- Offline Fallback Self-Test ---")
    print(f"Offline Source Used    : {offline_res.source}")
    print(f"Offline Rows Loaded    : {len(offline_res.weather_df)}")
    print(f"Offline Reason         : {offline_res.error_message}")


if __name__ == "__main__":
    _print_weather_report()
