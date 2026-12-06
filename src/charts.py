"""Matplotlib engineering charts for telemetry anomalies, weather, and What-If sizing.

Week 3 - Step 2 module for Project 8 (Telecom Tower Backup Power & Diesel Saver).
"""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from src.analytics import WhatIfParams, WhatIfResult
except ImportError:
    from analytics import WhatIfParams, WhatIfResult


def _empty_figure(title: str, message: str) -> plt.Figure:
    """Create a clean placeholder figure when input data is empty."""
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=110)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        fontsize=11,
        color="#475569",
        transform=ax.transAxes,
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")
    fig.tight_layout()
    return fig


def plot_telemetry_and_anomalies(
    trend_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    health_stats: dict[str, Any],
    low_soc_limit: float = 30.0,
) -> plt.Figure:
    """Plot fuel tank telemetry with Mean/Std limit lines and battery SoC with outage shading."""
    if trend_df.empty:
        return _empty_figure(
            "Tower Telemetry & Anomaly Monitor",
            "No valid telemetry records available to display.",
        )

    working = trend_df.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"], errors="coerce")
    working = working.dropna(subset=["timestamp"]).sort_values("timestamp")
    if working.empty:
        return _empty_figure(
            "Tower Telemetry & Anomaly Monitor",
            "No valid timestamps available to plot.",
        )

    fig, (ax_fuel, ax_soc) = plt.subplots(
        2, 1, figsize=(11, 6.8), dpi=110, sharex=True
    )

    timestamps = working["timestamp"]
    fuel_raw = working["fuel_tank_liters"].to_numpy(dtype=float)

    ax_fuel.plot(
        timestamps,
        fuel_raw,
        color="#64748b",
        linewidth=1.1,
        alpha=0.75,
        label="Fuel Reading (Cleaned NaNs)",
    )
    if "fuel_rolling_avg_liters" in working.columns:
        ax_fuel.plot(
            timestamps,
            working["fuel_rolling_avg_liters"].to_numpy(dtype=float),
            color="#0f766e",
            linewidth=2.0,
            label="6-Hour Rolling Avg (Repaired)",
        )

    fuel_mean = float(health_stats.get("fuel_level_mean", np.mean(fuel_raw)))
    fuel_std = float(health_stats.get("fuel_level_std", 0.0))
    z_thresh = float(health_stats.get("z_threshold", 2.5))

    if fuel_std > 0.0:
        upper_limit = fuel_mean + z_thresh * fuel_std
        lower_limit = max(0.0, fuel_mean - z_thresh * fuel_std)
        ax_fuel.axhline(
            upper_limit,
            color="#dc2626",
            linestyle="--",
            linewidth=1.2,
            label=f"Upper Spike Limit (Mean + {z_thresh} Std = {upper_limit:.1f} L)",
        )
        ax_fuel.axhline(
            lower_limit,
            color="#d97706",
            linestyle=":",
            linewidth=1.2,
            label=f"Lower Level Limit ({lower_limit:.1f} L)",
        )

    if not anomalies_df.empty:
        anom = anomalies_df.copy()
        anom["timestamp"] = pd.to_datetime(anom["timestamp"], errors="coerce")
        anom = anom.dropna(subset=["timestamp"])

        drops = anom[anom["anomaly_type"] == "ABNORMAL_FUEL_DROP"]
        if not drops.empty:
            ax_fuel.scatter(
                drops["timestamp"],
                drops["fuel_tank_liters"],
                color="#dc2626",
                marker="v",
                s=85,
                zorder=5,
                label="Abnormal Fuel Drop (Leak/Theft Risk)",
            )

        spikes = anom[anom["anomaly_type"].isin(["SENSOR_SPIKE", "ABNORMAL_FUEL_SURGE"])]
        if not spikes.empty:
            ax_fuel.scatter(
                spikes["timestamp"],
                spikes["fuel_tank_liters"],
                color="#ea580c",
                marker="X",
                s=90,
                zorder=5,
                label="Sensor Spike / Surge",
            )

    ax_fuel.set_title(
        "Diesel Fuel Tank Telemetry, Statistical Limits & Fault Flags",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    ax_fuel.set_ylabel("Fuel Level (Liters)")
    ax_fuel.grid(True, linestyle="--", alpha=0.28)
    ax_fuel.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # Bottom panel: Battery SoC + Outage Shading + Critical Limit Line
    soc_vals = working["battery_soc_pct"].to_numpy(dtype=float)
    ax_soc.plot(
        timestamps,
        soc_vals,
        color="#2563eb",
        linewidth=1.1,
        alpha=0.65,
        label="Battery SoC (%)",
    )
    if "soc_rolling_avg_pct" in working.columns:
        ax_soc.plot(
            timestamps,
            working["soc_rolling_avg_pct"].to_numpy(dtype=float),
            color="#1e3a8a",
            linewidth=2.0,
            label="6-Hour SoC Trend (%)",
        )

    is_outage = (working["grid_status"].astype(str) == "OUTAGE").to_numpy()
    if np.any(is_outage):
        ax_soc.fill_between(
            timestamps,
            0.0,
            105.0,
            where=is_outage,
            color="#fca5a5",
            alpha=0.25,
            label="Grid Outage Window",
        )

    ax_soc.axhline(
        low_soc_limit,
        color="#dc2626",
        linestyle="--",
        linewidth=1.3,
        label=f"Critical Battery SoC Limit ({low_soc_limit:.0f}%)",
    )
    ax_soc.set_ylim(0, 108)
    ax_soc.set_title(
        "Battery State of Charge (SoC) & Grid Outage Exposure",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    ax_soc.set_ylabel("Battery SoC (%)")
    ax_soc.set_xlabel("Timestamp")
    ax_soc.grid(True, linestyle="--", alpha=0.28)
    ax_soc.legend(loc="lower left", fontsize=8.5, framealpha=0.92, ncol=2)

    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax_soc.xaxis.set_major_locator(locator)
    ax_soc.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    fig.tight_layout()
    return fig


def plot_weather_and_solar_profile(
    weather_df: pd.DataFrame,
    location_name: str,
) -> plt.Figure:
    """Plot hourly Open-Meteo solar irradiance and ambient temperature with limit lines."""
    if weather_df.empty:
        return _empty_figure(
            f"Site Weather & Solar Profile ({location_name})",
            "No weather forecast records available.",
        )

    working = weather_df.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"], errors="coerce")
    working = working.dropna(subset=["timestamp"]).sort_values("timestamp")
    if working.empty:
        return _empty_figure(
            f"Site Weather & Solar Profile ({location_name})",
            "No valid weather timestamps available.",
        )

    fig, (ax_solar, ax_temp) = plt.subplots(1, 2, figsize=(11, 4.1), dpi=110)

    times = working["timestamp"]
    irrad = working["shortwave_radiation_wm2"].to_numpy(dtype=float)
    temps = working["temperature_2m_c"].to_numpy(dtype=float)

    ax_solar.plot(times, irrad, color="#d97706", linewidth=2.0, label="Solar Irradiance")
    ax_solar.fill_between(times, 0.0, irrad, color="#fde68a", alpha=0.55)
    ax_solar.axhline(
        500.0,
        color="#b45309",
        linestyle="--",
        linewidth=1.2,
        label="High Solar Yield Threshold (500 W/m2)",
    )
    ax_solar.set_title(
        f"{location_name} — Hourly Solar Irradiance",
        fontsize=11,
        fontweight="bold",
    )
    ax_solar.set_ylabel("Shortwave Radiation (W/m2)")
    ax_solar.set_xlabel("Time")
    ax_solar.set_ylim(bottom=0)
    ax_solar.grid(True, linestyle="--", alpha=0.28)
    ax_solar.legend(loc="upper right", fontsize=8.5)

    ax_temp.plot(
        times,
        temps,
        color="#e11d48",
        linewidth=2.0,
        marker="o",
        markersize=3.5,
        label="Ambient Temperature",
    )
    ax_temp.axhline(
        25.0,
        color="#334155",
        linestyle="--",
        linewidth=1.2,
        label="PV STC Reference (25 C)",
    )
    ax_temp.set_title(
        f"{location_name} — Ambient Temperature",
        fontsize=11,
        fontweight="bold",
    )
    ax_temp.set_ylabel("Temperature (C)")
    ax_temp.set_xlabel("Time")
    ax_temp.grid(True, linestyle="--", alpha=0.28)
    ax_temp.legend(loc="upper right", fontsize=8.5)

    for ax in (ax_solar, ax_temp):
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    fig.tight_layout()
    return fig


def plot_what_if_tradeoff(
    tradeoff_df: pd.DataFrame,
    params: WhatIfParams,
    sim_result: WhatIfResult,
) -> plt.Figure:
    """Plot solar sizing trade-off curves for generator hours, CapEx vs budget, and payback."""
    if tradeoff_df.empty:
        return _empty_figure(
            "What-If Sizing Trade-Off Analysis",
            "Trade-off curve data is empty.",
        )

    fig, (ax_dg, ax_cost) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=110)

    solar_x = tradeoff_df["solar_kw"].to_numpy(dtype=float)
    gen_y = tradeoff_df["new_gen_hours_per_day"].to_numpy(dtype=float)

    ax_dg.plot(
        solar_x,
        gen_y,
        color="#0284c7",
        marker="o",
        linewidth=2.2,
        label="Simulated DG Runtime",
    )
    ax_dg.axhline(
        sim_result.baseline_gen_hours_per_day,
        color="#dc2626",
        linestyle="--",
        linewidth=1.3,
        label=f"Baseline Outage ({sim_result.baseline_gen_hours_per_day:.2f} hrs/day)",
    )
    ax_dg.axvline(
        params.added_solar_kw,
        color="#0f766e",
        linestyle=":",
        linewidth=1.5,
        label=f"Selected Solar ({params.added_solar_kw:.1f} kW)",
    )
    ax_dg.scatter(
        [params.added_solar_kw],
        [sim_result.new_gen_hours_per_day],
        color="#0f766e",
        s=90,
        zorder=5,
    )
    ax_dg.set_title(
        "Added Solar Capacity vs. Daily Generator Hours",
        fontsize=11,
        fontweight="bold",
    )
    ax_dg.set_xlabel("Added Solar Capacity (kW)")
    ax_dg.set_ylabel("Diesel Generator Runtime (hrs/day)")
    ax_dg.set_ylim(bottom=-0.2)
    ax_dg.grid(True, linestyle="--", alpha=0.28)
    ax_dg.legend(loc="upper right", fontsize=8.5)

    # Right subplot: CapEx vs Budget + Payback Months on twin axis
    capex_m = tradeoff_df["estimated_capex_pkr"].to_numpy(dtype=float) / 1_000_000.0
    budget_m = params.budget_pkr / 1_000_000.0

    line1 = ax_cost.plot(
        solar_x,
        capex_m,
        color="#4f46e5",
        marker="s",
        linewidth=2.0,
        label="Estimated CapEx (M PKR)",
    )
    line2 = ax_cost.axhline(
        budget_m,
        color="#dc2626",
        linestyle="--",
        linewidth=1.3,
        label=f"Budget Limit ({budget_m:.2f}M PKR)",
    )
    ax_cost.axvline(
        params.added_solar_kw,
        color="#0f766e",
        linestyle=":",
        linewidth=1.5,
    )
    ax_cost.set_title(
        "CapEx Budget Check & Payback Period",
        fontsize=11,
        fontweight="bold",
    )
    ax_cost.set_xlabel("Added Solar Capacity (kW)")
    ax_cost.set_ylabel("System CapEx (Million PKR)", color="#4f46e5")
    ax_cost.grid(True, linestyle="--", alpha=0.28)

    ax_payback = ax_cost.twinx()
    payback_y = tradeoff_df["payback_months"].to_numpy(dtype=float)
    line3 = ax_payback.plot(
        solar_x,
        payback_y,
        color="#d97706",
        marker="^",
        linestyle="-.",
        linewidth=1.8,
        label="Payback (Months)",
    )
    ax_payback.set_ylabel("Payback Period (Months)", color="#d97706")

    handles = [*line1, line2, *line3]
    labels = [h.get_label() for h in handles]
    ax_cost.legend(handles, labels, loc="upper left", fontsize=8.2, framealpha=0.92)

    fig.tight_layout()
    return fig


def plot_hourly_dispatch(
    dispatch_df: pd.DataFrame,
    tower_load_kw: float,
) -> plt.Figure:
    """Plot the simulated 24-hour outage energy mix (Solar, Battery, Diesel DG)."""
    if dispatch_df.empty:
        return _empty_figure(
            "24-Hour Outage Energy Dispatch Mix",
            "Hourly dispatch breakdown is not available.",
        )

    fig, ax = plt.subplots(figsize=(11, 4.0), dpi=110)

    hours = dispatch_df["hour"].to_numpy(dtype=int)
    solar_kwh = dispatch_df["solar_used_kwh"].to_numpy(dtype=float)
    battery_kwh = dispatch_df["battery_used_kwh"].to_numpy(dtype=float)
    dg_kwh = dispatch_df["generator_hours"].to_numpy(dtype=float) * float(tower_load_kw)

    ax.bar(hours, solar_kwh, color="#f59e0b", label="Solar Used During Outage (kWh)")
    ax.bar(
        hours,
        battery_kwh,
        bottom=solar_kwh,
        color="#10b981",
        label="Lithium Battery Used (kWh)",
    )
    ax.bar(
        hours,
        dg_kwh,
        bottom=solar_kwh + battery_kwh,
        color="#ef4444",
        label="Diesel Generator Needed (kWh)",
    )

    ax.set_title(
        "Simulated 24-Hour Outage Energy Dispatch & Battery State",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    ax.set_xlabel("Hour of Day (00:00 - 23:00)")
    ax.set_ylabel("Outage Energy Served (kWh)")
    ax.set_xticks(hours)
    ax.grid(True, axis="y", linestyle="--", alpha=0.28)

    ax_soc = ax.twinx()
    soc_line = ax_soc.plot(
        hours,
        dispatch_df["battery_soc_kwh"].to_numpy(dtype=float),
        color="#1d4ed8",
        marker="o",
        markersize=3.8,
        linewidth=1.8,
        label="Battery Stored Energy (kWh)",
    )
    ax_soc.set_ylabel("Battery Stored Energy (kWh)", color="#1d4ed8")
    ax_soc.set_ylim(bottom=0)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_soc.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5, framealpha=0.92, ncol=2)

    fig.tight_layout()
    return fig
