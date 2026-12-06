# Telecom Tower Backup Power & Diesel Saver (Project 8 — CE-303)

An interactive Python data analytics and decision-support dashboard built for **CE-303: Computer Programming in Python** (Department of Electronic Engineering, The Islamia University of Bahawalpur).

The system analyzes messy telecom tower power logs, flags abnormal diesel fuel drops (potential leaks/theft) and faulty sensor spikes, fetches live hourly solar irradiance and ambient temperature from Open-Meteo (with automatic offline JSON/CSV fallback), and provides a **"What-If" Sizing Calculator** showing how adding solar PV panels and lithium battery backup cuts daily diesel generator runtime and fuel costs.

---

## System Architecture

```text
Live Public API (Open-Meteo) ──(requests + try/except)──▶ src/weather_api.py ──▶ data/cache/ (JSON & CSV)
                                                                 │
Messy CSV / Uploaded Logs ─────(re + pandas + numpy)──────▶ src/data_cleaner.py
                                                                 │
                                                                 ▼
                                                        src/analytics.py (KPIs, GroupBy, What-If Dispatch)
                                                                 │
                                                                 ▼
                                                        src/charts.py (Matplotlib Subplots & Limit Lines)
                                                                 │
                                                                 ▼
                                                        app.py (Streamlit Dashboard & CSV/TXT Exports)
```

---

## Key Features

- **Data Health Box & Regex Cleaning (`src/data_cleaner.py`)**
  - Deduplicates repeated rows (`drop_duplicates`), validates tower IDs with regex (`^TWR-\d{4}$`) and timestamps, coerces numeric fields (`pd.to_numeric(..., errors="coerce")`), and interpolates missing cells.
  - Detects extreme fuel spikes (`SENSOR_SPIKE`) and sudden fuel drops (`ABNORMAL_FUEL_DROP`) using NumPy **Mean and Standard Deviation** (with Leave-One-Out Z-score support on small test CSVs `< 25` rows).
- **Live Open-Meteo API & Offline Backup (`src/weather_api.py`)**
  - Fetches live hourly `temperature_2m` and `shortwave_radiation` across 6 Pakistani tower site presets (defaulting to Bahawalpur: `29.3956, 71.6836`).
  - Automatically saves `data/cache/weather_cache.json` and `data/cache/weather_cache.csv`, and falls back seamlessly (`Live API → JSON cache → CSV cache → Built-in 24h fallback`) when disconnected from the internet.
- **Engineering Analytics & "What-If" Sizing Simulator (`src/analytics.py`)**
  - Computes 6-hour rolling averages, outage exposure, cycle-aware net fuel consumption, suspected fuel loss, solar peak-to-average ratio, and Pandas `groupby("tower_id")` summaries.
  - Models a steady-state 24-hour dispatch cycle with PV temperature derating (`0.4%/°C` above `25°C`), lithium Depth-of-Discharge (DoD) safety limits, CapEx vs. budget checks, payback period, and CO₂ avoided.
- **Matplotlib Engineering Charts & Interactive UI (`src/charts.py`, `app.py`)**
  - Multi-panel Matplotlib plots with clear axis units and limit lines (`Mean ± k·Std`, `30%` critical SoC limit, `500 W/m²` solar yield threshold, `25°C` STC temperature reference, and CapEx budget limit).
  - Supports **Custom CSV Upload** (`try/except` protected) and downloadable **Summary Reports (`.csv` and `.txt`)** plus **Cleaned Telemetry (`.csv`)**.

---

## Dashboard Library Choice (Streamlit vs. Gradio)

Week 1 prototypes compared Streamlit ([`experiments/app_streamlit_test.py`](experiments/app_streamlit_test.py)) and Gradio ([`experiments/app_gradio_test.py`](experiments/app_gradio_test.py)):
- **Streamlit** was selected for the final dashboard because it natively supports multi-column metric cards (Data Health Box), sidebar sliders, tabbed layouts, Matplotlib subplots, custom CSV uploaders, and multiple file download buttons.
- **Gradio** is concise for single-function inputs/outputs, though less flexible for multi-panel engineering dashboards.

---

## Repository Structure

```text
telecom-tower-diesel-saver/
├── app.py                              # Main Streamlit dashboard entry point
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation & deployment guide
├── .gitignore                          # Excludes __pycache__, venvs, and IDE files
├── data/
│   ├── raw/
│   │   └── tower_logs_messy.csv        # 351-row synthetic messy telemetry dataset
│   └── cache/
│       ├── weather_cache.json          # Offline Open-Meteo JSON backup
│       └── weather_cache.csv           # Offline Open-Meteo CSV backup
├── experiments/                        # Week 1 API, CSV generator, and UI prototypes
│   ├── README.md
│   ├── test_api.py
│   ├── generate_sample_csv.py
│   ├── app_streamlit_test.py
│   └── app_gradio_test.py
├── src/
│   ├── data_cleaner.py                 # Regex validation, cleaning, Mean/Std anomaly detection
│   ├── weather_api.py                  # Open-Meteo fetcher + JSON/CSV offline fallback
│   ├── analytics.py                    # NumPy/Pandas KPIs, GroupBy, What-If sizing & exports
│   └── charts.py                       # Matplotlib engineering charts with limit lines
└── tests/
    └── test_edge_cases.py              # Edge-case stress test suite (unittest)
```

---

## Local Setup & Usage

1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
2. **Run the Streamlit dashboard:**
   ```powershell
   streamlit run app.py
   ```
3. **Run standalone module CLI checks (optional):**
   ```powershell
   python src/data_cleaner.py
   python src/weather_api.py
   python src/analytics.py
   ```
4. **Run the edge-case stress test suite:**
   ```powershell
   python -m unittest discover -s tests -v
   ```

---

## Custom CSV Upload Format

Uploaded `.csv` files must contain the following header columns:

| Column | Example | Validation / Handling |
| :--- | :--- | :--- |
| `timestamp` | `2026-10-01 00:00` | Validated by regex and parsed to `datetime` |
| `tower_id` | `TWR-0101` | Must match `^TWR-\d{4}$` |
| `grid_status` | `ON` or `OUTAGE` | Trimmed & uppercased (`UNKNOWN` fallback) |
| `battery_soc_pct` | `78.5` | Clamped to `[0, 100]`; blanks interpolated |
| `solar_gen_kw` | `4.50` | Negatives coerced to `NaN`; blanks interpolated |
| `fuel_tank_liters` | `485.71` | Blanks interpolated; spikes/drops flagged via Mean & Std |

---

## Deploying on Streamlit Community Cloud

1. Push all project files (`app.py`, `src/`, `data/`, `requirements.txt`, `README.md`) to GitHub on branch `main`.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select repository `abdullah-embedded/telecom-tower-diesel-saver`, branch `main`, and set **Main file path** to `app.py`.
4. Click **Deploy** to publish the live web URL.
