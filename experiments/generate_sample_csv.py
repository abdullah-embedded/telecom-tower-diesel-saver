from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    total_rows = 350

    start_time = datetime(2026, 10, 1, 0, 0)
    timestamps = [
        (start_time + timedelta(hours=idx)).strftime("%Y-%m-%d %H:%M")
        for idx in range(total_rows)
    ]

    valid_tower_ids = ["TWR-0101", "TWR-0102", "TWR-0205", "TWR-0310"]
    tower_ids = list(rng.choice(valid_tower_ids, size=total_rows))

    grid_status = list(rng.choice(["ON", "OUTAGE"], size=total_rows, p=[0.72, 0.28]))
    battery_soc = np.clip(rng.normal(78.0, 14.0, size=total_rows), 15.0, 100.0).round(1)
    solar_kw = np.where(
        (np.arange(total_rows) % 24 >= 7) & (np.arange(total_rows) % 24 <= 17),
        np.clip(rng.normal(4.5, 1.4, size=total_rows), 0.2, 8.0),
        0.0,
    ).round(2)

    fuel_liters = np.linspace(500.0, 140.0, total_rows) + rng.normal(0.0, 1.5, size=total_rows)
    fuel_liters = np.round(np.clip(fuel_liters, 20.0, 520.0), 2)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "tower_id": tower_ids,
        "grid_status": grid_status,
        "battery_soc_pct": battery_soc,
        "solar_gen_kw": solar_kw,
        "fuel_tank_liters": fuel_liters,
    })

    # Inject invalid IDs, missing cells, fuel anomalies, and a duplicate row
    df.loc[[12, 88, 174], "tower_id"] = ["BAD-ID", "twr_99", "INVALID"]
    df.loc[[25, 140, 260], "fuel_tank_liters"] = np.nan
    df.loc[[45, 210], "battery_soc_pct"] = np.nan
    df.loc[95, "fuel_tank_liters"] = max(10.0, df.loc[94, "fuel_tank_liters"] - 85.0)
    df.loc[190, "fuel_tank_liters"] = 999.9
    df = pd.concat([df, df.iloc[[10]]], ignore_index=True)

    output_file = output_dir / "tower_logs_messy.csv"
    df.to_csv(output_file, index=False)
    print(f"Generated {len(df)} rows in {output_file}")


if __name__ == "__main__":
    main()