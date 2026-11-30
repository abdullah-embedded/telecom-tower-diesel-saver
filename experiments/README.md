# Project 8: Telecom Tower Backup Power & Diesel Saver (CE-303)

## Week 1 Progress
- Set up project folder structure (`data/raw`, `experiments`, `src`) and `requirements.txt`.
- Verified live hourly weather and solar irradiance data from Open-Meteo using `requests`.
- Generated a 351-row messy sample log (`data/raw/tower_logs_messy.csv`) with invalid tower IDs, missing values, a duplicate row, and fuel anomalies.
- Prototyped and compared **Streamlit** and **Gradio** for interactive sliders and metrics.

## Library Choice Note (Streamlit vs. Gradio)
- **Streamlit** is chosen for the main dashboard because it provides clean multi-section layouts, sidebars, data tables, file uploaders, and easy report downloads.
- **Gradio** is fast for single-function UIs, though less structured for multi-panel engineering dashboards.
