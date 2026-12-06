"""Interactive Streamlit dashboard for Telecom Tower Backup Power & Diesel Saver.

Week 3 - Step 2 main application for Project 8 (CE-303).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.analytics import (
    WhatIfParams,
    add_rolling_trends,
    build_summary_report_df,
    build_summary_report_text,
    compute_telemetry_kpis,
    compute_tower_summary,
    generate_solar_tradeoff_curve,
    run_what_if_simulation,
)
from src.charts import (
    plot_hourly_dispatch,
    plot_telemetry_and_anomalies,
    plot_weather_and_solar_profile,
    plot_what_if_tradeoff,
)
from src.data_cleaner import DEFAULT_RAW_CSV, CleaningResult, clean_tower_logs
from src.weather_api import DEFAULT_SITE, SITE_PRESETS, WeatherResult, fetch_weather_data


@st.cache_data(ttl=900, show_spinner=False)
def _cached_fetch_weather(site_name: str, force_offline: bool) -> WeatherResult:
    """Cache Open-Meteo weather calls across slider interactions."""
    return fetch_weather_data(
        location_name=site_name,
        forecast_days=1,
        force_offline=force_offline,
    )


def _render_matplotlib_figure(fig: plt.Figure) -> None:
    """Display a Matplotlib figure and close it immediately to avoid memory leaks."""
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def _render_data_health_box(
    clean_res: CleaningResult,
    weather_res: WeatherResult,
    data_label: str,
) -> None:
    """Render the mandatory Data Health Box showing cleaning and API status."""
    stats = clean_res.health_stats
    rejected_total = stats.get("total_rejected_rows", 0)

    with st.container(border=True):
        st.subheader("Data Health Box")
        st.caption(
            f"Telemetry Source: **{data_label}** | "
            f"Weather Source: **{weather_res.source}** "
            f"({weather_res.location_name}, updated `{weather_res.fetched_at}`)"
        )

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Rows Loaded", stats.get("total_rows_loaded", 0))
        col2.metric(
            "Rejected (Regex / Dups)",
            rejected_total,
            delta=(
                f"{stats.get('duplicates_removed', 0)} dup, "
                f"{stats.get('invalid_tower_id_rows', 0)} ID, "
                f"{stats.get('invalid_timestamp_rows', 0)} ts"
            ),
            delta_color="off",
        )
        col3.metric("Missing Cells Filled", stats.get("missing_cells_filled", 0))
        col4.metric("Clean Rows Kept", stats.get("clean_rows_remaining", 0))
        col5.metric(
            "Fuel Anomalies",
            stats.get("fuel_anomalies_detected", 0),
            delta="Live API" if weather_res.is_live else "Offline Cache",
            delta_color="normal" if weather_res.is_live else "inverse",
        )

        if not weather_res.is_live and weather_res.error_message:
            st.warning(f"Offline Weather Mode Active: {weather_res.error_message}")


def _load_telemetry_safe(
    uploaded_file: Any, z_threshold: float
) -> tuple[CleaningResult | None, str]:
    """Load either the uploaded CSV or default messy dataset inside try/except."""
    if uploaded_file is not None:
        source: Any = uploaded_file
        label = f"Uploaded CSV ({uploaded_file.name})"
    else:
        source = Path(DEFAULT_RAW_CSV)
        label = f"Default Dataset ({DEFAULT_RAW_CSV})"

    try:
        result = clean_tower_logs(source=source, z_threshold=z_threshold)
        return result, label
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        st.error(f"Could not process telemetry CSV ({label}): {exc}")
        return None, label


def main() -> None:
    st.set_page_config(
        page_title="Telecom Tower Diesel Saver",
        page_icon="📡",
        layout="wide",
    )

    st.title("Telecom Tower Backup Power & Diesel Saver")
    st.caption(
        "CE-303 Analytics & Decision Dashboard | Regex Cleaning, "
        "Mean/Std Fuel Anomaly Audit, Live Open-Meteo Solar API & What-If Sizing"
    )

    # --- Sidebar Controls ---
    st.sidebar.header("1. Data & Anomaly Settings")
    uploaded_file = st.sidebar.file_uploader(
        "Upload Custom Tower Telemetry CSV",
        type=["csv"],
        help=(
            "Required columns: timestamp, tower_id, grid_status, "
            "battery_soc_pct, solar_gen_kw, fuel_tank_liters"
        ),
    )
    z_threshold = st.sidebar.slider(
        "Anomaly Limit (Mean +/- k * Std)",
        min_value=1.5,
        max_value=4.0,
        value=2.5,
        step=0.1,
    )
    low_soc_limit = st.sidebar.slider(
        "Critical Battery SoC Limit (%)",
        min_value=15,
        max_value=50,
        value=30,
        step=5,
    )

    st.sidebar.header("2. Site Weather & API Mode")
    site_names = list(SITE_PRESETS.keys())
    default_site_idx = site_names.index(DEFAULT_SITE) if DEFAULT_SITE in site_names else 0
    site_name = st.sidebar.selectbox("Tower Site Location", site_names, index=default_site_idx)
    force_offline = st.sidebar.checkbox("Simulate Offline Mode (Use Local Cache)", value=False)

    # Load and clean telemetry safely
    clean_res, data_label = _load_telemetry_safe(uploaded_file, z_threshold)
    if clean_res is None:
        st.info(
            "Please upload a valid CSV containing: timestamp, tower_id, grid_status, "
            "battery_soc_pct, solar_gen_kw, fuel_tank_liters."
        )
        st.stop()

    weather_res = _cached_fetch_weather(site_name=site_name, force_offline=force_offline)

    trend_df = add_rolling_trends(clean_res.cleaned_df, window_hours=6)
    kpis = compute_telemetry_kpis(
        trend_df, clean_res.anomalies_df, low_soc_threshold=float(low_soc_limit)
    )
    tower_summary_df = compute_tower_summary(trend_df)

    # --- Sidebar What-If Calculator Sliders ---
    st.sidebar.header("3. What-If Sizing Calculator")
    use_observed_outage = st.sidebar.checkbox(
        "Match CSV Observed Outage Hours",
        value=True,
        help="Automatically uses outage duration observed in the loaded CSV.",
    )
    observed_outage = float(kpis["estimated_daily_outage_hours"])
    manual_outage = st.sidebar.slider(
        "Daily Grid Outage Hours",
        min_value=0.0,
        max_value=24.0,
        value=round(observed_outage * 2.0) / 2.0 if observed_outage > 0 else 6.5,
        step=0.5,
        disabled=use_observed_outage,
    )
    active_outage_hours = observed_outage if use_observed_outage else manual_outage
    st.sidebar.caption(f"Active simulation outage: **{active_outage_hours:.2f} hrs/day**")

    tower_load_kw = st.sidebar.slider("Tower Load (kW)", 1.0, 12.0, 3.5, 0.5)
    added_solar_kw = st.sidebar.slider("Added Solar PV Capacity (kW)", 0.0, 20.0, 6.0, 0.5)
    lithium_battery_kwh = st.sidebar.slider("Lithium Backup Bank (kWh)", 0.0, 50.0, 10.0, 1.0)
    battery_dod_pct = st.sidebar.slider("Battery DoD Safety Limit (%)", 50, 95, 85, 5)
    diesel_price_pkr = st.sidebar.slider("Diesel Fuel Price (PKR/L)", 150, 450, 265, 5)
    budget_pkr = st.sidebar.slider(
        "CapEx Budget Limit (PKR)",
        min_value=200_000,
        max_value=4_000_000,
        value=1_500_000,
        step=50_000,
    )

    what_if_params = WhatIfParams(
        tower_load_kw=float(tower_load_kw),
        daily_outage_hours=float(active_outage_hours),
        added_solar_kw=float(added_solar_kw),
        lithium_battery_kwh=float(lithium_battery_kwh),
        battery_dod_pct=float(battery_dod_pct),
        diesel_price_pkr_per_liter=float(diesel_price_pkr),
        budget_pkr=float(budget_pkr),
    )
    sim_result = run_what_if_simulation(
        params=what_if_params,
        weather_df=weather_res.weather_df,
        telemetry_kpis=kpis,
    )
    tradeoff_df = generate_solar_tradeoff_curve(
        base_params=what_if_params,
        weather_df=weather_res.weather_df,
    )

    # --- Top Data Health Box ---
    _render_data_health_box(clean_res, weather_res, data_label)

    # --- Dashboard Tabs ---
    tab_telemetry, tab_whatif, tab_weather, tab_export = st.tabs(
        [
            "Telemetry & Fuel Anomalies",
            "What-If Sizing & Trade-Offs",
            "Site Weather & Tower Summary",
            "Data Audit & Report Export",
        ]
    )

    with tab_telemetry:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Net Fuel Consumed",
            f"{kpis['net_fuel_consumed_liters']:.1f} L",
            delta=f"{kpis['avg_daily_fuel_burn_liters']:.1f} L/day",
            delta_color="off",
        )
        k2.metric(
            "Suspected Fuel Loss",
            f"{kpis['suspected_fuel_loss_liters']:.1f} L",
            delta=f"{kpis['fuel_drops_count']} drop(s), {kpis['sensor_spikes_count']} spike(s)",
            delta_color="inverse" if kpis["suspected_fuel_loss_liters"] > 0 else "off",
        )
        k3.metric(
            "Grid Outage Exposure",
            f"{kpis['outage_rate_pct']:.1f}%",
            delta=f"~{kpis['estimated_daily_outage_hours']:.2f} hrs/day",
            delta_color="off",
        )
        k4.metric(
            "Avg / Min Battery SoC",
            f"{kpis['avg_battery_soc_pct']:.1f}% / {kpis['min_battery_soc_pct']:.1f}%",
            delta=f"{kpis['low_battery_events']} low-SoC event(s)",
            delta_color="inverse" if kpis["low_battery_events"] > 0 else "off",
        )

        fig_telemetry = plot_telemetry_and_anomalies(
            trend_df=trend_df,
            anomalies_df=clean_res.anomalies_df,
            health_stats=clean_res.health_stats,
            low_soc_limit=float(low_soc_limit),
        )
        _render_matplotlib_figure(fig_telemetry)

        st.subheader("Detected Fuel Anomalies (Mean & Standard Deviation)")
        if clean_res.anomalies_df.empty:
            st.success("No abnormal fuel drops or sensor spikes detected at the current Z-score threshold.")
        else:
            st.warning(
                f"Flagged {len(clean_res.anomalies_df)} anomalous fuel record(s). "
                "Inspect potential leaks, theft events, or faulty tank sensors below:"
            )
            display_cols = [
                "timestamp",
                "tower_id",
                "grid_status",
                "fuel_tank_liters",
                "fuel_change_liters",
                "fuel_level_z_score",
                "fuel_change_z_score",
                "anomaly_type",
                "anomaly_reason",
            ]
            st.dataframe(clean_res.anomalies_df[display_cols], hide_index=True)

    with tab_whatif:
        w1, w2, w3, w4 = st.columns(4)
        w1.metric(
            "Generator Runtime",
            f"{sim_result.new_gen_hours_per_day:.2f} hrs/day",
            delta=f"-{sim_result.gen_hours_saved_per_day:.2f} hrs (-{sim_result.gen_hours_reduction_pct:.1f}%)",
        )
        w2.metric(
            "Daily Diesel Saved",
            f"{sim_result.daily_fuel_saved_liters:.2f} L/day",
            delta=f"PKR {sim_result.annual_cost_saved_pkr:,.0f}/year",
        )
        w3.metric(
            "Estimated CapEx",
            f"PKR {sim_result.estimated_capex_pkr:,.0f}",
            delta="Within Budget" if sim_result.within_budget else f"Over by PKR {sim_result.budget_gap_pkr:,.0f}",
            delta_color="normal" if sim_result.within_budget else "inverse",
        )
        payback_label = (
            f"{sim_result.payback_months:.1f} months"
            if sim_result.payback_months is not None
            else "N/A"
        )
        w4.metric(
            "Estimated Payback",
            payback_label,
            delta=f"{sim_result.annual_co2_saved_kg:,.0f} kg CO2/yr avoided",
        )

        with st.container(border=True):
            st.subheader("Engineering Recommendations")
            for note in sim_result.recommendations:
                st.write(f"- {note}")

        fig_tradeoff = plot_what_if_tradeoff(
            tradeoff_df=tradeoff_df,
            params=what_if_params,
            sim_result=sim_result,
        )
        _render_matplotlib_figure(fig_tradeoff)

        fig_dispatch = plot_hourly_dispatch(
            dispatch_df=sim_result.hourly_dispatch_df,
            tower_load_kw=float(tower_load_kw),
        )
        _render_matplotlib_figure(fig_dispatch)

    with tab_weather:
        ws = weather_res.summary
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Avg / Max Ambient Temp", f"{ws['avg_temp_c']} C / {ws['max_temp_c']} C")
        m2.metric("Peak Solar Irradiance", f"{ws['peak_irradiance_wm2']} W/m2")
        m3.metric("Daily Peak Sun Hours", f"{ws['avg_daily_peak_sun_hours']} PSH")
        m4.metric("PV Heat Derating Loss", f"{sim_result.temp_derating_pct:.1f}%")

        fig_weather = plot_weather_and_solar_profile(
            weather_df=weather_res.weather_df,
            location_name=weather_res.location_name,
        )
        _render_matplotlib_figure(fig_weather)

        st.subheader("Per-Tower Telemetry Summary (Pandas GroupBy)")
        if tower_summary_df.empty:
            st.info("No valid tower groups to summarize.")
        else:
            st.dataframe(tower_summary_df, hide_index=True)

    with tab_export:
        summary_df = build_summary_report_df(
            health_stats=clean_res.health_stats,
            telemetry_kpis=kpis,
            what_if_result=sim_result,
            weather_source=weather_res.source,
            location_name=weather_res.location_name,
        )
        summary_txt = build_summary_report_text(
            health_stats=clean_res.health_stats,
            telemetry_kpis=kpis,
            what_if_result=sim_result,
            weather_source=weather_res.source,
            location_name=weather_res.location_name,
        )

        st.subheader("Download Reports & Cleaned Data")
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            label="Download Summary Report (.csv)",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name="tower_diesel_summary_report.csv",
            mime="text/csv",
        )
        d2.download_button(
            label="Download Engineering Report (.txt)",
            data=summary_txt.encode("utf-8"),
            file_name="tower_diesel_summary_report.txt",
            mime="text/plain",
        )
        d3.download_button(
            label="Download Cleaned Telemetry (.csv)",
            data=trend_df.to_csv(index=False).encode("utf-8"),
            file_name="tower_logs_cleaned.csv",
            mime="text/csv",
        )

        st.subheader("Summary Report Preview")
        summary_display_df = summary_df.assign(Value=summary_df["Value"].astype(str))
        st.dataframe(summary_display_df, hide_index=True)

        st.subheader("Rejected Rows (Duplicates & Regex Failures)")
        if clean_res.rejected_df.empty:
            st.success("All rows in the input CSV passed deduplication and regex checks.")
        else:
            st.dataframe(clean_res.rejected_df.astype(str), hide_index=True)

        with st.expander("Preview Cleaned Telemetry Table (First 50 Rows)"):
            st.dataframe(trend_df.head(50), hide_index=True)


if __name__ == "__main__":
    main()
