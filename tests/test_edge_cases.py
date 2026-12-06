"""Week 4 Step 1: Edge-case stress tests for cleaner, API fallback, analytics, charts, and app."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib.pyplot as plt
import pandas as pd
from streamlit.testing.v1 import AppTest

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
from src.data_cleaner import clean_tower_logs
from src.weather_api import fetch_weather_data

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestDataCleanerEdgeCases(unittest.TestCase):
    """Stress tests for CSV parsing, regex checks, missing values, and anomaly limits."""

    def test_messy_sample_dataset_exact_counts(self) -> None:
        res = clean_tower_logs("data/raw/tower_logs_messy.csv", z_threshold=2.5)
        stats = res.health_stats
        self.assertEqual(stats["total_rows_loaded"], 351)
        self.assertEqual(stats["duplicates_removed"], 1)
        self.assertEqual(stats["invalid_tower_id_rows"], 3)
        self.assertEqual(stats["missing_cells_filled"], 5)
        self.assertEqual(stats["clean_rows_remaining"], 347)
        self.assertEqual(stats["fuel_anomalies_detected"], 2)
        self.assertEqual(
            set(res.anomalies_df["anomaly_type"]),
            {"ABNORMAL_FUEL_DROP", "SENSOR_SPIKE"},
        )

    def test_small_messy_demo_csv_with_text_errors_and_bad_rows(self) -> None:
        csv_text = "\n".join(
            [
                "timestamp,tower_id,grid_status,battery_soc_pct,solar_gen_kw,fuel_tank_liters",
                "2026-11-01 08:00,TWR-0101,on,85.0,2.5,400.0",
                "2026-11-01 09:00,TWR-0101,outage,,3.2,398.5",
                "2026-11-01 10:00,bad_id,ON,75.0,4.0,397.0",
                "bad-timestamp,TWR-0101,ON,75.0,4.0,396.0",
                "2026-11-01 11:00,TWR-0101,OUTAGE,140.0,-1.5,ERR",
                "2026-11-01 12:00,TWR-0101,OUTAGE,60.0,4.5,395.0",
                "2026-11-01 13:00,TWR-0101,OUTAGE,55.0,4.2,393.5",
                "2026-11-01 14:00,TWR-0101,ON,62.0,3.8,392.0",
                "2026-11-01 15:00,TWR-0101,ON,68.0,2.9,390.5",
                "2026-11-01 16:00,TWR-0101,OUTAGE,64.0,1.5,310.0",
                "2026-11-01 17:00,TWR-0101,ON,70.0,0.4,389.0",
                "2026-11-01 18:00,TWR-0101,ON,74.0,0.0,999.9",
                "2026-11-01 19:00,TWR-0101,ON,76.0,0.0,387.5",
            ]
        )
        res = clean_tower_logs(io.StringIO(csv_text), z_threshold=2.5)
        self.assertEqual(res.health_stats["invalid_tower_id_rows"], 1)
        self.assertEqual(res.health_stats["invalid_timestamp_rows"], 1)
        self.assertEqual(res.health_stats["clean_rows_remaining"], 11)
        self.assertFalse(res.cleaned_df["battery_soc_pct"].isna().any())
        self.assertFalse(res.cleaned_df["fuel_tank_liters"].isna().any())
        self.assertGreaterEqual(res.health_stats["fuel_anomalies_detected"], 2)

    def test_tiny_8_row_demo_csv_still_detects_obvious_spike_and_drop(self) -> None:
        csv_text = "\n".join(
            [
                "timestamp,tower_id,grid_status,battery_soc_pct,solar_gen_kw,fuel_tank_liters",
                "2026-11-01 08:00,TWR-0101,ON,80.0,2.0,400.0",
                "2026-11-01 09:00,TWR-0101,ON,79.0,3.0,399.0",
                "2026-11-01 10:00,TWR-0101,OUTAGE,75.0,4.0,398.0",
                "2026-11-01 11:00,TWR-0101,OUTAGE,70.0,4.5,310.0",
                "2026-11-01 12:00,TWR-0101,ON,75.0,4.8,396.0",
                "2026-11-01 13:00,TWR-0101,ON,80.0,4.0,999.9",
                "2026-11-01 14:00,TWR-0101,ON,82.0,3.2,394.0",
                "2026-11-01 15:00,TWR-0101,ON,84.0,2.0,393.0",
            ]
        )
        res = clean_tower_logs(io.StringIO(csv_text), z_threshold=2.5)
        self.assertEqual(res.health_stats["clean_rows_remaining"], 8)
        self.assertIn("SENSOR_SPIKE", set(res.anomalies_df["anomaly_type"]))
        self.assertIn("ABNORMAL_FUEL_DROP", set(res.anomalies_df["anomaly_type"]))

    def test_tiny_8_row_clean_csv_has_zero_false_positives(self) -> None:
        csv_text = "\n".join(
            [
                "timestamp,tower_id,grid_status,battery_soc_pct,solar_gen_kw,fuel_tank_liters",
                "2026-11-01 08:00,TWR-0101,ON,80.0,2.0,400.0",
                "2026-11-01 09:00,TWR-0101,ON,79.0,3.0,399.0",
                "2026-11-01 10:00,TWR-0101,OUTAGE,75.0,4.0,397.8",
                "2026-11-01 11:00,TWR-0101,OUTAGE,70.0,4.5,396.2",
                "2026-11-01 12:00,TWR-0101,ON,75.0,4.8,395.1",
                "2026-11-01 13:00,TWR-0101,ON,80.0,4.0,394.0",
                "2026-11-01 14:00,TWR-0101,ON,82.0,3.2,392.9",
                "2026-11-01 15:00,TWR-0101,ON,84.0,2.0,391.5",
            ]
        )
        res = clean_tower_logs(io.StringIO(csv_text), z_threshold=2.5)
        self.assertEqual(res.health_stats["clean_rows_remaining"], 8)
        self.assertEqual(res.health_stats["fuel_anomalies_detected"], 0)

    def test_all_invalid_rows_and_single_row_and_bad_headers(self) -> None:
        all_bad_csv = "\n".join(
            [
                "timestamp,tower_id,grid_status,battery_soc_pct,solar_gen_kw,fuel_tank_liters",
                "2026-11-01 08:00,BAD-1,ON,80.0,2.0,400.0",
                "2026-11-01 09:00,twr_2,OUTAGE,75.0,3.0,398.0",
            ]
        )
        res_empty = clean_tower_logs(io.StringIO(all_bad_csv))
        self.assertEqual(res_empty.health_stats["clean_rows_remaining"], 0)
        self.assertTrue(res_empty.cleaned_df.empty)

        one_row_csv = "\n".join(
            [
                "timestamp,tower_id,grid_status,battery_soc_pct,solar_gen_kw,fuel_tank_liters",
                "2026-11-01 08:00,TWR-0101,ON,80.0,2.0,400.0",
            ]
        )
        res_one = clean_tower_logs(io.StringIO(one_row_csv))
        self.assertEqual(res_one.health_stats["clean_rows_remaining"], 1)
        self.assertEqual(res_one.health_stats["fuel_anomalies_detected"], 0)

        with self.assertRaises(ValueError):
            clean_tower_logs(io.StringIO("col_a,col_b\n1,2\n"))

        with self.assertRaises(ValueError):
            clean_tower_logs(io.StringIO(""))

        with self.assertRaises(FileNotFoundError):
            clean_tower_logs("data/raw/does_not_exist.csv")


class TestWeatherOfflineFallbacks(unittest.TestCase):
    """Stress tests for unreachable API and corrupted local cache fallbacks."""

    def test_fallback_chain_json_csv_and_builtin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            json_path = tmp / "weather_cache.json"
            csv_path = tmp / "weather_cache.csv"

            # 1) Unreachable API + valid CSV cache + corrupted JSON cache -> uses CSV cache
            json_path.write_text("{corrupt json", encoding="utf-8")
            pd.DataFrame(
                {
                    "timestamp": ["2026-12-06 00:00", "2026-12-06 12:00"],
                    "temperature_2m_c": [18.0, 28.0],
                    "shortwave_radiation_wm2": [0.0, 600.0],
                }
            ).to_csv(csv_path, index=False)

            res_csv = fetch_weather_data(
                location_name="Multan",
                api_url="http://127.0.0.1:9/unreachable",
                json_cache_path=json_path,
                csv_cache_path=csv_path,
                timeout_seconds=1,
            )
            self.assertFalse(res_csv.is_live)
            self.assertEqual(res_csv.source, "Offline Cache (CSV)")
            self.assertEqual(len(res_csv.weather_df), 2)

            # 2) Unreachable API + missing/corrupt both caches -> uses Built-in Offline Fallback
            csv_path.write_text("bad,headers\n1,2\n", encoding="utf-8")
            res_builtin = fetch_weather_data(
                location_name="Lahore",
                api_url="http://127.0.0.1:9/unreachable",
                json_cache_path=json_path,
                csv_cache_path=csv_path,
                timeout_seconds=1,
            )
            self.assertFalse(res_builtin.is_live)
            self.assertEqual(res_builtin.source, "Built-in Offline Fallback")
            self.assertEqual(len(res_builtin.weather_df), 24)


class TestAnalyticsAndChartsEdgeCases(unittest.TestCase):
    """Stress tests for empty data, extreme slider limits, and Matplotlib rendering."""

    def test_empty_telemetry_and_extreme_what_if_sliders(self) -> None:
        empty_clean = clean_tower_logs(
            io.StringIO(
                "timestamp,tower_id,grid_status,battery_soc_pct,solar_gen_kw,fuel_tank_liters\n"
                "2026-11-01 08:00,BAD,ON,80.0,2.0,400.0\n"
            )
        )
        trend_empty = add_rolling_trends(empty_clean.cleaned_df)
        kpis_empty = compute_telemetry_kpis(trend_empty, empty_clean.anomalies_df)
        tower_empty = compute_tower_summary(trend_empty)
        self.assertEqual(kpis_empty["total_clean_records"], 0)
        self.assertTrue(tower_empty.empty)

        # Extreme 1: 0 outage, 0 solar, 0 battery, 0 diesel price
        zero_params = WhatIfParams(
            tower_load_kw=1.0,
            daily_outage_hours=0.0,
            added_solar_kw=0.0,
            lithium_battery_kwh=0.0,
            diesel_price_pkr_per_liter=0.0,
            budget_pkr=200_000.0,
        )
        sim_zero = run_what_if_simulation(zero_params)
        self.assertEqual(sim_zero.new_gen_hours_per_day, 0.0)
        self.assertEqual(sim_zero.payback_months, 0.0)

        # Extreme 2: 24h outage, 0 solar, 10 kWh battery -> steady-state Day 2 must burn 24h DG
        offgrid_no_solar = WhatIfParams(
            tower_load_kw=4.0,
            daily_outage_hours=24.0,
            added_solar_kw=0.0,
            lithium_battery_kwh=10.0,
            budget_pkr=200_000.0,
        )
        sim_offgrid = run_what_if_simulation(offgrid_no_solar)
        self.assertEqual(sim_offgrid.new_gen_hours_per_day, 24.0)
        self.assertFalse(sim_offgrid.within_budget)

        # Charts render safely even on empty telemetry
        tradeoff = generate_solar_tradeoff_curve(zero_params)
        figs = [
            plot_telemetry_and_anomalies(
                trend_empty, empty_clean.anomalies_df, empty_clean.health_stats
            ),
            plot_weather_and_solar_profile(pd.DataFrame(), "Bahawalpur"),
            plot_what_if_tradeoff(tradeoff, zero_params, sim_zero),
            plot_hourly_dispatch(sim_zero.hourly_dispatch_df, zero_params.tower_load_kw),
        ]
        for fig in figs:
            self.assertIsNotNone(fig)
            plt.close(fig)

        report_df = build_summary_report_df(
            empty_clean.health_stats, kpis_empty, sim_zero, "Offline Cache", "Bahawalpur"
        )
        report_txt = build_summary_report_text(
            empty_clean.health_stats, kpis_empty, sim_zero, "Offline Cache", "Bahawalpur"
        )
        self.assertFalse(report_df.empty)
        self.assertIn("TELECOM TOWER DIESEL SAVER", report_txt)


class TestStreamlitAppEndToEnd(unittest.TestCase):
    """Verify app.py survives offline mode and extreme slider stress tests."""

    def test_app_extreme_sliders_and_offline_mode(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=30).run()
        self.assertFalse(at.exception)

        # Toggle offline mode + uncheck CSV-matched outage hours -> set extreme 24h outage & max solar/battery
        at.sidebar.checkbox[0].check()
        at.sidebar.checkbox[1].uncheck()
        at.run()
        self.assertFalse(at.exception)

        at.sidebar.slider[2].set_value(24.0)  # Daily Grid Outage Hours
        at.sidebar.slider[3].set_value(12.0)  # Tower Load (kW)
        at.sidebar.slider[4].set_value(20.0)  # Added Solar PV Capacity (kW)
        at.sidebar.slider[5].set_value(50.0)  # Lithium Backup Bank (kWh)
        at.sidebar.slider[8].set_value(200_000)  # CapEx Budget Limit (PKR)
        at.run()
        self.assertFalse(at.exception)

        # Minimum boundary sliders: 0 outage, 0 solar, 0 battery
        at.sidebar.slider[2].set_value(0.0)
        at.sidebar.slider[4].set_value(0.0)
        at.sidebar.slider[5].set_value(0.0)
        at.run()
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
