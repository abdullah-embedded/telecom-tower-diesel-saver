"""Core NumPy/Pandas telemetry analytics and What-If sizing engine.

Week 3 - Step 1 module for Project 8 (Telecom Tower Backup Power & Diesel Saver).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# Contiguous daytime-to-evening outage window so battery does not artificially micro-cycle.
_OUTAGE_HOUR_PRIORITY = (
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 10,
    9, 22, 23, 8, 7, 6, 5, 4, 3, 2, 1, 0,
)

# Typical fallback 24-hour irradiance (W/m2) & temperature (C) if weather_df is omitted.
_DEFAULT_24H_IRRADIANCE = np.array(
    [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        35.0, 180.0, 390.0, 590.0, 740.0, 830.0,
        860.0, 820.0, 720.0, 560.0, 350.0, 140.0,
        15.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ],
    dtype=float,
)
_DEFAULT_24H_TEMP_C = np.array(
    [
        21.0, 20.2, 19.5, 19.0, 18.8, 19.2,
        21.0, 23.8, 27.0, 30.1, 32.8, 34.9,
        36.2, 37.0, 37.1, 36.4, 34.8, 32.5,
        29.8, 27.6, 25.8, 24.4, 23.1, 22.0,
    ],
    dtype=float,
)


@dataclass
class WhatIfParams:
    """User-adjustable constraints for the What-If sizing calculator."""

    tower_load_kw: float = 3.5
    daily_outage_hours: float = 6.5
    added_solar_kw: float = 6.0
    lithium_battery_kwh: float = 10.0
    battery_dod_pct: float = 85.0
    diesel_price_pkr_per_liter: float = 265.0
    budget_pkr: float = 1_500_000.0
    generator_burn_lph: float | None = None
    solar_cost_per_kw_pkr: float = 110_000.0
    battery_cost_per_kwh_pkr: float = 65_000.0


@dataclass
class WhatIfResult:
    """Calculated daily/annual fuel savings, CapEx, payback, and advice."""

    baseline_gen_hours_per_day: float
    new_gen_hours_per_day: float
    gen_hours_saved_per_day: float
    gen_hours_reduction_pct: float
    baseline_daily_fuel_liters: float
    new_daily_fuel_liters: float
    daily_fuel_saved_liters: float
    daily_cost_saved_pkr: float
    monthly_cost_saved_pkr: float
    annual_cost_saved_pkr: float
    annual_co2_saved_kg: float
    daily_solar_yield_kwh: float
    estimated_capex_pkr: float
    within_budget: bool
    budget_gap_pkr: float
    payback_months: float | None
    temp_derating_pct: float
    recommendations: list[str]
    hourly_dispatch_df: pd.DataFrame


def add_rolling_trends(df: pd.DataFrame, window_hours: int = 6) -> pd.DataFrame:
    """Add moving-average trend columns for fuel, SoC, and solar generation."""
    enriched = df.copy()
    if enriched.empty:
        enriched["fuel_rolling_avg_liters"] = pd.Series(dtype="float64")
        enriched["soc_rolling_avg_pct"] = pd.Series(dtype="float64")
        enriched["solar_rolling_avg_kw"] = pd.Series(dtype="float64")
        return enriched

    window = max(1, int(window_hours))
    fuel_series = (
        enriched["fuel_tank_liters_repaired"]
        if "fuel_tank_liters_repaired" in enriched.columns
        else enriched["fuel_tank_liters"]
    )
    enriched["fuel_rolling_avg_liters"] = (
        fuel_series.rolling(window=window, min_periods=1).mean().round(2)
    )
    enriched["soc_rolling_avg_pct"] = (
        enriched["battery_soc_pct"].rolling(window=window, min_periods=1).mean().round(1)
    )
    enriched["solar_rolling_avg_kw"] = (
        enriched["solar_gen_kw"].rolling(window=window, min_periods=1).mean().round(2)
    )
    return enriched


def _estimate_cycle_fuel_consumed(fuel_values: np.ndarray, refuel_jump_l: float = 10.0) -> float:
    """Estimate total fuel burned across refuel cycles while ignoring small jitter."""
    if fuel_values.size < 2:
        return 0.0

    # Smooth slightly with 3-point window or compare across detected refuel boundaries.
    total_consumed = 0.0
    cycle_start_level = float(fuel_values[0])
    prev_level = float(fuel_values[0])

    for val in fuel_values[1:]:
        current = float(val)
        if current - prev_level >= refuel_jump_l:
            total_consumed += max(0.0, cycle_start_level - prev_level)
            cycle_start_level = current
        prev_level = current

    total_consumed += max(0.0, cycle_start_level - prev_level)
    return round(float(total_consumed), 2)


def compute_telemetry_kpis(
    cleaned_df: pd.DataFrame,
    anomalies_df: pd.DataFrame | None = None,
    low_soc_threshold: float = 30.0,
) -> dict[str, Any]:
    """Compute core NumPy and Pandas telemetry KPIs from cleaned tower logs."""
    if cleaned_df.empty:
        return {
            "total_clean_records": 0,
            "unique_towers": 0,
            "outage_records": 0,
            "outage_rate_pct": 0.0,
            "estimated_daily_outage_hours": 0.0,
            "duration_days": 0.0,
            "net_fuel_consumed_liters": 0.0,
            "avg_daily_fuel_burn_liters": 0.0,
            "suspected_fuel_loss_liters": 0.0,
            "sensor_spikes_count": 0,
            "fuel_drops_count": 0,
            "avg_battery_soc_pct": 0.0,
            "min_battery_soc_pct": 0.0,
            "low_battery_events": 0,
            "mean_solar_kw": 0.0,
            "peak_solar_kw": 0.0,
            "solar_peak_to_avg_ratio": 0.0,
        }

    total_records = int(len(cleaned_df))
    grid_arr = cleaned_df["grid_status"].astype(str).to_numpy()
    soc_arr = cleaned_df["battery_soc_pct"].to_numpy(dtype=float)
    solar_arr = cleaned_df["solar_gen_kw"].to_numpy(dtype=float)
    fuel_col = (
        "fuel_tank_liters_repaired"
        if "fuel_tank_liters_repaired" in cleaned_df.columns
        else "fuel_tank_liters"
    )
    fuel_arr = cleaned_df[fuel_col].to_numpy(dtype=float)

    outage_count = int(np.sum(grid_arr == "OUTAGE"))
    outage_rate_pct = (outage_count / total_records) * 100.0
    estimated_daily_outage_hours = (outage_count / total_records) * 24.0

    timestamps = pd.to_datetime(cleaned_df["timestamp"], errors="coerce").dropna()
    if len(timestamps) >= 2:
        span_hours = max(
            1.0,
            (timestamps.max() - timestamps.min()).total_seconds() / 3600.0 + 1.0,
        )
    else:
        span_hours = float(max(1, total_records))
    duration_days = span_hours / 24.0

    net_fuel_consumed = _estimate_cycle_fuel_consumed(fuel_arr)
    avg_daily_burn = net_fuel_consumed / max(duration_days, 1.0 / 24.0)

    suspected_loss = 0.0
    sensor_spikes = 0
    fuel_drops = 0
    if anomalies_df is not None and not anomalies_df.empty:
        drop_mask = anomalies_df["anomaly_type"] == "ABNORMAL_FUEL_DROP"
        spike_mask = anomalies_df["anomaly_type"] == "SENSOR_SPIKE"
        fuel_drops = int(drop_mask.sum())
        sensor_spikes = int(spike_mask.sum())
        if drop_mask.any():
            suspected_loss = float(
                np.sum(np.abs(anomalies_df.loc[drop_mask, "fuel_change_liters"].to_numpy(dtype=float)))
            )

    mean_solar = float(np.mean(solar_arr))
    peak_solar = float(np.max(solar_arr))
    peak_ratio = (peak_solar / mean_solar) if mean_solar > 0.0 else 0.0

    return {
        "total_clean_records": total_records,
        "unique_towers": int(cleaned_df["tower_id"].nunique()),
        "outage_records": outage_count,
        "outage_rate_pct": round(outage_rate_pct, 1),
        "estimated_daily_outage_hours": round(estimated_daily_outage_hours, 2),
        "duration_days": round(duration_days, 2),
        "net_fuel_consumed_liters": round(net_fuel_consumed, 2),
        "avg_daily_fuel_burn_liters": round(avg_daily_burn, 2),
        "suspected_fuel_loss_liters": round(suspected_loss, 2),
        "sensor_spikes_count": sensor_spikes,
        "fuel_drops_count": fuel_drops,
        "avg_battery_soc_pct": round(float(np.mean(soc_arr)), 1),
        "min_battery_soc_pct": round(float(np.min(soc_arr)), 1),
        "low_battery_events": int(np.sum(soc_arr < low_soc_threshold)),
        "mean_solar_kw": round(mean_solar, 2),
        "peak_solar_kw": round(peak_solar, 2),
        "solar_peak_to_avg_ratio": round(peak_ratio, 2),
    }


def compute_tower_summary(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Group cleaned telemetry by tower_id to summarize outages, SoC, solar, and faults."""
    if cleaned_df.empty:
        return pd.DataFrame(
            columns=[
                "tower_id",
                "records_count",
                "outage_records",
                "outage_pct",
                "avg_battery_soc_pct",
                "min_battery_soc_pct",
                "avg_solar_kw",
                "peak_solar_kw",
                "anomalies_count",
            ]
        )

    working = cleaned_df.copy()
    working["_is_outage"] = (working["grid_status"] == "OUTAGE").astype(int)
    if "is_fuel_anomaly" not in working.columns:
        working["is_fuel_anomaly"] = False
    working["_is_anomaly"] = working["is_fuel_anomaly"].astype(int)

    grouped = (
        working.groupby("tower_id", as_index=False)
        .agg(
            records_count=("tower_id", "count"),
            outage_records=("_is_outage", "sum"),
            avg_battery_soc_pct=("battery_soc_pct", "mean"),
            min_battery_soc_pct=("battery_soc_pct", "min"),
            avg_solar_kw=("solar_gen_kw", "mean"),
            peak_solar_kw=("solar_gen_kw", "max"),
            anomalies_count=("_is_anomaly", "sum"),
        )
        .sort_values("tower_id")
        .reset_index(drop=True)
    )
    grouped["outage_pct"] = (
        (grouped["outage_records"] / grouped["records_count"]) * 100.0
    ).round(1)
    grouped["avg_battery_soc_pct"] = grouped["avg_battery_soc_pct"].round(1)
    grouped["min_battery_soc_pct"] = grouped["min_battery_soc_pct"].round(1)
    grouped["avg_solar_kw"] = grouped["avg_solar_kw"].round(2)
    grouped["peak_solar_kw"] = grouped["peak_solar_kw"].round(2)

    column_order = [
        "tower_id",
        "records_count",
        "outage_records",
        "outage_pct",
        "avg_battery_soc_pct",
        "min_battery_soc_pct",
        "avg_solar_kw",
        "peak_solar_kw",
        "anomalies_count",
    ]
    return grouped[column_order]


def _extract_24h_weather_profile(
    weather_df: pd.DataFrame | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a clean 24-hour (0..23) irradiance and temperature profile."""
    if weather_df is None or weather_df.empty:
        return _DEFAULT_24H_IRRADIANCE.copy(), _DEFAULT_24H_TEMP_C.copy()

    working = weather_df.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"], errors="coerce")
    working = working.dropna(subset=["timestamp"])
    if working.empty:
        return _DEFAULT_24H_IRRADIANCE.copy(), _DEFAULT_24H_TEMP_C.copy()

    working["hour"] = working["timestamp"].dt.hour
    hourly = working.groupby("hour", as_index=True)[
        ["shortwave_radiation_wm2", "temperature_2m_c"]
    ].mean()

    full_hours = pd.Index(range(24), name="hour")
    hourly = hourly.reindex(full_hours).interpolate(method="linear").bfill().ffill()

    irrad = np.clip(hourly["shortwave_radiation_wm2"].to_numpy(dtype=float), 0.0, None)
    temp_c = hourly["temperature_2m_c"].to_numpy(dtype=float)
    return irrad, temp_c


def _build_outage_schedule(daily_outage_hours: float) -> np.ndarray:
    """Distribute fractional daily outage hours cleanly across a 24-hour schedule."""
    remaining = float(np.clip(daily_outage_hours, 0.0, 24.0))
    schedule = np.zeros(24, dtype=float)
    for hour in _OUTAGE_HOUR_PRIORITY:
        if remaining <= 0.0:
            break
        alloc = min(1.0, remaining)
        schedule[hour] = alloc
        remaining -= alloc
    return schedule


def run_what_if_simulation(
    params: WhatIfParams,
    weather_df: pd.DataFrame | None = None,
    telemetry_kpis: dict[str, Any] | None = None,
) -> WhatIfResult:
    """Simulate 24-hour solar + lithium dispatch and compute diesel savings & payback."""
    load_kw = max(0.2, float(params.tower_load_kw))
    outage_hours = float(np.clip(params.daily_outage_hours, 0.0, 24.0))
    solar_kw_cap = max(0.0, float(params.added_solar_kw))
    battery_kwh = max(0.0, float(params.lithium_battery_kwh))
    dod_frac = float(np.clip(params.battery_dod_pct, 10.0, 100.0)) / 100.0
    diesel_price = max(0.0, float(params.diesel_price_pkr_per_liter))
    budget_pkr = max(0.0, float(params.budget_pkr))

    dg_burn_lph = (
        max(0.1, float(params.generator_burn_lph))
        if params.generator_burn_lph is not None
        else round(0.7 + 0.45 * load_kw, 3)
    )

    irrad_wm2, temp_c = _extract_24h_weather_profile(weather_df)

    # Temperature derating (~0.4% loss per C above 25 C) and 80% system performance ratio.
    temp_factor = np.clip(1.0 - 0.004 * np.maximum(0.0, temp_c - 25.0), 0.75, 1.05)
    daytime_mask = irrad_wm2 > 0.0
    avg_derating_pct = (
        float(np.mean((1.0 - temp_factor[daytime_mask]) * 100.0))
        if np.any(daytime_mask)
        else 0.0
    )

    hourly_solar_kw = solar_kw_cap * (irrad_wm2 / 1000.0) * temp_factor * 0.80
    outage_schedule = _build_outage_schedule(outage_hours)

    usable_battery_kwh = battery_kwh * dod_frac * 0.92
    rectifier_charge_kw = 0.35 * battery_kwh

    # Run a 2-day (48-hour) loop and keep Day 2 for steady-state battery behavior.
    soc_kwh = 0.5 * usable_battery_kwh
    day2_rows: list[dict[str, float | int]] = []

    for step in range(48):
        hour = step % 24
        outage_frac = float(outage_schedule[hour])
        grid_frac = 1.0 - outage_frac
        solar_avail_kw = float(hourly_solar_kw[hour])

        # 1) Grid-ON fraction: grid feeds load, solar + grid rectifier top up battery.
        if grid_frac > 0.0 and usable_battery_kwh > 0.0:
            charge_room = usable_battery_kwh - soc_kwh
            solar_to_batt = min(charge_room, solar_avail_kw * grid_frac)
            soc_kwh += solar_to_batt
            grid_to_batt = min(
                usable_battery_kwh - soc_kwh, rectifier_charge_kw * grid_frac
            )
            soc_kwh += grid_to_batt

        # 2) Grid-OUTAGE fraction: solar -> battery -> diesel generator.
        outage_energy_need = load_kw * outage_frac
        solar_outage_energy = solar_avail_kw * outage_frac
        solar_to_load = min(outage_energy_need, solar_outage_energy)
        excess_solar = max(0.0, solar_outage_energy - solar_to_load)

        if excess_solar > 0.0 and usable_battery_kwh > 0.0:
            soc_kwh = min(usable_battery_kwh, soc_kwh + excess_solar)

        deficit_kwh = max(0.0, outage_energy_need - solar_to_load)
        battery_to_load = min(deficit_kwh, soc_kwh)
        soc_kwh -= battery_to_load

        gen_energy_kwh = max(0.0, deficit_kwh - battery_to_load)
        gen_hours_step = gen_energy_kwh / load_kw

        if step >= 24:
            day2_rows.append(
                {
                    "hour": hour,
                    "outage_hours": round(outage_frac, 2),
                    "solar_kw": round(solar_avail_kw, 2),
                    "solar_used_kwh": round(solar_to_load, 2),
                    "battery_used_kwh": round(battery_to_load, 2),
                    "generator_hours": round(gen_hours_step, 3),
                    "battery_soc_kwh": round(soc_kwh, 2),
                }
            )

    dispatch_df = pd.DataFrame(day2_rows)
    new_gen_hours = float(dispatch_df["generator_hours"].sum())
    baseline_gen_hours = outage_hours
    gen_hours_saved = max(0.0, baseline_gen_hours - new_gen_hours)
    reduction_pct = (
        (gen_hours_saved / baseline_gen_hours) * 100.0
        if baseline_gen_hours > 0.0
        else 0.0
    )

    baseline_fuel = baseline_gen_hours * dg_burn_lph
    new_fuel = new_gen_hours * dg_burn_lph
    daily_fuel_saved = max(0.0, baseline_fuel - new_fuel)

    daily_cost_saved = daily_fuel_saved * diesel_price
    monthly_cost_saved = daily_cost_saved * 30.0
    annual_cost_saved = daily_cost_saved * 365.0
    annual_co2_saved = daily_fuel_saved * 365.0 * 2.68

    estimated_capex = (
        solar_kw_cap * params.solar_cost_per_kw_pkr
        + battery_kwh * params.battery_cost_per_kwh_pkr
    )
    within_budget = estimated_capex <= budget_pkr
    budget_gap = estimated_capex - budget_pkr

    payback_months = (
        round(estimated_capex / monthly_cost_saved, 1)
        if estimated_capex > 0.0 and monthly_cost_saved > 0.0
        else (0.0 if estimated_capex == 0.0 else None)
    )

    recommendations = _generate_recommendations(
        params=params,
        gen_hours_saved=gen_hours_saved,
        reduction_pct=reduction_pct,
        daily_fuel_saved=daily_fuel_saved,
        estimated_capex=estimated_capex,
        within_budget=within_budget,
        budget_gap=budget_gap,
        payback_months=payback_months,
        telemetry_kpis=telemetry_kpis,
    )

    return WhatIfResult(
        baseline_gen_hours_per_day=round(baseline_gen_hours, 2),
        new_gen_hours_per_day=round(new_gen_hours, 2),
        gen_hours_saved_per_day=round(gen_hours_saved, 2),
        gen_hours_reduction_pct=round(reduction_pct, 1),
        baseline_daily_fuel_liters=round(baseline_fuel, 2),
        new_daily_fuel_liters=round(new_fuel, 2),
        daily_fuel_saved_liters=round(daily_fuel_saved, 2),
        daily_cost_saved_pkr=round(daily_cost_saved, 0),
        monthly_cost_saved_pkr=round(monthly_cost_saved, 0),
        annual_cost_saved_pkr=round(annual_cost_saved, 0),
        annual_co2_saved_kg=round(annual_co2_saved, 1),
        daily_solar_yield_kwh=round(float(np.sum(hourly_solar_kw)), 2),
        estimated_capex_pkr=round(estimated_capex, 0),
        within_budget=within_budget,
        budget_gap_pkr=round(budget_gap, 0),
        payback_months=payback_months,
        temp_derating_pct=round(avg_derating_pct, 1),
        recommendations=recommendations,
        hourly_dispatch_df=dispatch_df,
    )


def _generate_recommendations(
    params: WhatIfParams,
    gen_hours_saved: float,
    reduction_pct: float,
    daily_fuel_saved: float,
    estimated_capex: float,
    within_budget: bool,
    budget_gap: float,
    payback_months: float | None,
    telemetry_kpis: dict[str, Any] | None,
) -> list[str]:
    """Generate practical engineering recommendations from simulation and telemetry."""
    advice: list[str] = []

    if telemetry_kpis and telemetry_kpis.get("suspected_fuel_loss_liters", 0.0) > 0.0:
        loss = telemetry_kpis["suspected_fuel_loss_liters"]
        advice.append(
            f"URGENT AUDIT: {loss:.1f} L abnormal fuel drop detected in tower logs — "
            "inspect tank lock, fuel lines, and level sensor before sizing upgrades."
        )

    if telemetry_kpis and telemetry_kpis.get("low_battery_events", 0) > 0:
        events = telemetry_kpis["low_battery_events"]
        advice.append(
            f"Battery health alert: {events} readings fell below 30% SoC; prioritize "
            "lithium backup to prevent deep-discharge outages."
        )

    if within_budget:
        advice.append(
            f"Within CapEx budget: estimated PKR {estimated_capex:,.0f} fits within "
            f"PKR {params.budget_pkr:,.0f} limit."
        )
    else:
        advice.append(
            f"Over budget by PKR {budget_gap:,.0f}: consider trimming solar or lithium "
            "capacity or phasing installation."
        )

    if params.daily_outage_hours == 0:
        advice.append("With 0 daily outage hours, diesel backup is already idle.")
    elif gen_hours_saved > 0:
        payback_text = (
            f"Estimated payback: {payback_months:.1f} months."
            if payback_months is not None
            else "Payback could not be determined."
        )
        advice.append(
            f"Cuts generator runtime by {gen_hours_saved:.2f} hrs/day ({reduction_pct:.1f}%), "
            f"saving {daily_fuel_saved:.2f} L/day. {payback_text}"
        )
    else:
        advice.append(
            "Current solar/lithium configuration achieves 0 generator savings; increase "
            "solar kW or lithium kWh to offset outage demand."
        )

    return advice


def generate_solar_tradeoff_curve(
    base_params: WhatIfParams,
    weather_df: pd.DataFrame | None = None,
    solar_steps_kw: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0),
) -> pd.DataFrame:
    """Sweep added solar capacities to generate trade-off data for Matplotlib plots."""
    rows: list[dict[str, Any]] = []
    for solar_kw in solar_steps_kw:
        trial_params = WhatIfParams(
            tower_load_kw=base_params.tower_load_kw,
            daily_outage_hours=base_params.daily_outage_hours,
            added_solar_kw=float(solar_kw),
            lithium_battery_kwh=base_params.lithium_battery_kwh,
            battery_dod_pct=base_params.battery_dod_pct,
            diesel_price_pkr_per_liter=base_params.diesel_price_pkr_per_liter,
            budget_pkr=base_params.budget_pkr,
            generator_burn_lph=base_params.generator_burn_lph,
            solar_cost_per_kw_pkr=base_params.solar_cost_per_kw_pkr,
            battery_cost_per_kwh_pkr=base_params.battery_cost_per_kwh_pkr,
        )
        sim = run_what_if_simulation(trial_params, weather_df=weather_df)
        rows.append(
            {
                "solar_kw": float(solar_kw),
                "new_gen_hours_per_day": sim.new_gen_hours_per_day,
                "daily_fuel_saved_liters": sim.daily_fuel_saved_liters,
                "annual_cost_saved_pkr": sim.annual_cost_saved_pkr,
                "estimated_capex_pkr": sim.estimated_capex_pkr,
                "payback_months": sim.payback_months if sim.payback_months is not None else np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_summary_report_df(
    health_stats: dict[str, Any],
    telemetry_kpis: dict[str, Any],
    what_if_result: WhatIfResult,
    weather_source: str,
    location_name: str,
) -> pd.DataFrame:
    """Create a tidy tabular summary report suitable for CSV export."""
    records = [
        ("Site", location_name, ""),
        ("Weather Data Source", weather_source, ""),
        ("Raw Rows Loaded", health_stats.get("total_rows_loaded", 0), "rows"),
        ("Duplicates Removed", health_stats.get("duplicates_removed", 0), "rows"),
        ("Invalid Tower IDs Rejected", health_stats.get("invalid_tower_id_rows", 0), "rows"),
        ("Missing Cells Filled", health_stats.get("missing_cells_filled", 0), "cells"),
        ("Clean Rows Remaining", health_stats.get("clean_rows_remaining", 0), "rows"),
        ("Fuel Anomalies Flagged", health_stats.get("fuel_anomalies_detected", 0), "rows"),
        ("Estimated Daily Outage Hours", telemetry_kpis.get("estimated_daily_outage_hours", 0.0), "hrs/day"),
        ("Net Fuel Consumed (Log)", telemetry_kpis.get("net_fuel_consumed_liters", 0.0), "L"),
        ("Suspected Fuel Loss (Drops)", telemetry_kpis.get("suspected_fuel_loss_liters", 0.0), "L"),
        ("Baseline Generator Hours", what_if_result.baseline_gen_hours_per_day, "hrs/day"),
        ("Optimized Generator Hours", what_if_result.new_gen_hours_per_day, "hrs/day"),
        ("Daily Diesel Saved", what_if_result.daily_fuel_saved_liters, "L/day"),
        ("Annual Cost Saved", what_if_result.annual_cost_saved_pkr, "PKR/year"),
        ("Annual CO2 Avoided", what_if_result.annual_co2_saved_kg, "kg/year"),
        ("Estimated CapEx", what_if_result.estimated_capex_pkr, "PKR"),
        ("Payback Period", what_if_result.payback_months if what_if_result.payback_months is not None else "N/A", "months"),
    ]
    return pd.DataFrame(records, columns=["Metric", "Value", "Unit"])


def build_summary_report_text(
    health_stats: dict[str, Any],
    telemetry_kpis: dict[str, Any],
    what_if_result: WhatIfResult,
    weather_source: str,
    location_name: str,
) -> str:
    """Format a plain-text engineering summary report for .txt download."""
    lines = [
        "TELECOM TOWER DIESEL SAVER - ENGINEERING SUMMARY REPORT",
        "=" * 60,
        f"Site Location          : {location_name}",
        f"Weather API Status     : {weather_source}",
        "",
        "1. DATA HEALTH & CLEANING",
        f"   Raw Rows Loaded     : {health_stats.get('total_rows_loaded', 0)}",
        f"   Duplicates Removed  : {health_stats.get('duplicates_removed', 0)}",
        f"   Invalid Tower IDs   : {health_stats.get('invalid_tower_id_rows', 0)}",
        f"   Missing Cells Filled: {health_stats.get('missing_cells_filled', 0)}",
        f"   Clean Rows Kept     : {health_stats.get('clean_rows_remaining', 0)}",
        f"   Fuel Anomalies      : {health_stats.get('fuel_anomalies_detected', 0)}",
        "",
        "2. TELEMETRY & FAULT METRICS",
        f"   Outage Rate         : {telemetry_kpis.get('outage_rate_pct', 0.0)}% "
        f"(~{telemetry_kpis.get('estimated_daily_outage_hours', 0.0)} hrs/day)",
        f"   Net Fuel Consumed   : {telemetry_kpis.get('net_fuel_consumed_liters', 0.0)} L "
        f"({telemetry_kpis.get('avg_daily_fuel_burn_liters', 0.0)} L/day)",
        f"   Suspected Fuel Loss : {telemetry_kpis.get('suspected_fuel_loss_liters', 0.0)} L",
        f"   Avg / Min SoC       : {telemetry_kpis.get('avg_battery_soc_pct', 0.0)}% / "
        f"{telemetry_kpis.get('min_battery_soc_pct', 0.0)}%",
        "",
        "3. WHAT-IF SIZING SIMULATION",
        f"   Baseline DG Runtime : {what_if_result.baseline_gen_hours_per_day} hrs/day",
        f"   New DG Runtime      : {what_if_result.new_gen_hours_per_day} hrs/day "
        f"(-{what_if_result.gen_hours_reduction_pct}%)",
        f"   Daily Diesel Saved  : {what_if_result.daily_fuel_saved_liters} L/day",
        f"   Annual Cost Saved   : PKR {what_if_result.annual_cost_saved_pkr:,.0f}",
        f"   Annual CO2 Avoided  : {what_if_result.annual_co2_saved_kg} kg",
        f"   Estimated CapEx     : PKR {what_if_result.estimated_capex_pkr:,.0f}",
        f"   Payback Period      : {what_if_result.payback_months} months",
        "",
        "4. RECOMMENDATIONS",
    ]
    for idx, note in enumerate(what_if_result.recommendations, start=1):
        lines.append(f"   {idx}. {note}")
    return "\n".join(lines)


def _run_cli_demo() -> None:
    """Run an end-to-end analytics & What-If check using Week 2 modules."""
    try:
        from src.data_cleaner import clean_tower_logs
        from src.weather_api import fetch_weather_data
    except ImportError:
        from data_cleaner import clean_tower_logs
        from weather_api import fetch_weather_data

    clean_res = clean_tower_logs()
    weather_res = fetch_weather_data()

    trend_df = add_rolling_trends(clean_res.cleaned_df, window_hours=6)
    kpis = compute_telemetry_kpis(trend_df, clean_res.anomalies_df)
    tower_summary = compute_tower_summary(trend_df)

    params = WhatIfParams(
        tower_load_kw=3.5,
        daily_outage_hours=kpis["estimated_daily_outage_hours"],
        added_solar_kw=6.0,
        lithium_battery_kwh=10.0,
        diesel_price_pkr_per_liter=265.0,
        budget_pkr=1_500_000.0,
    )
    sim = run_what_if_simulation(params, weather_df=weather_res.weather_df, telemetry_kpis=kpis)
    tradeoff = generate_solar_tradeoff_curve(params, weather_df=weather_res.weather_df)

    print("=" * 68)
    print("TELECOM TOWER DIESEL SAVER - ANALYTICS & WHAT-IF REPORT")
    print("=" * 68)
    print(f"Weather Source         : {weather_res.source} ({weather_res.location_name})")
    print(f"Telemetry KPIs         : {kpis}")
    print("\n--- Per-Tower Summary ---")
    print(tower_summary.to_string(index=False))
    print("\n--- What-If Trade-off Curve (Added Solar kW) ---")
    print(tradeoff.to_string(index=False))
    print("\n" + build_summary_report_text(
        clean_res.health_stats, kpis, sim, weather_res.source, weather_res.location_name
    ))


if __name__ == "__main__":
    _run_cli_demo()
