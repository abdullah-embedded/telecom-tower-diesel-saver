import streamlit as st

st.set_page_config(page_title="Streamlit Prototype - Project 8")
st.title("Telecom Tower Diesel Saver — Streamlit Test")

outage_hours = st.slider("Daily Grid Outage Hours", min_value=0, max_value=24, value=6)
solar_kw = st.slider("Added Solar Capacity (kW)", min_value=0.0, max_value=15.0, value=3.0, step=0.5)

estimated_daily_fuel_saved = round(outage_hours * solar_kw * 0.18, 2)
st.metric("Estimated Daily Diesel Saved (L)", estimated_daily_fuel_saved)