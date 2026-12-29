"""AQI-X dashboard.  Run from the project root:  streamlit run src/app.py"""

import faulthandler
faulthandler.enable()

import json
import os
import subprocess
import sys
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

from database import DB_PATH, ROOT, create_table, get_observations, upsert_observations
from forecast import IST, latest_forecast
from openaq import RAW_PATH, parse

UNITS = {"PM2.5": "µg/m³", "PM10": "µg/m³", "AT": "°C", "RH": "%", "WS": "m/s", "WD": "°"}
NAMES = {"PM2.5": "PM2.5", "PM10": "PM10", "AT": "Temperature",
         "RH": "Humidity", "WS": "Wind speed", "WD": "Wind direction"}

st.set_page_config(page_title="AQI-X", page_icon="🌫️", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1050px; padding-top: 4.5rem}
.hero {background: linear-gradient(135deg,#0f2c3f,#146c70); color: white;
       border-radius: 18px; padding: 28px 32px; margin: 8px 0 14px}
.hero .big {font-size: 4.2rem; font-weight: 800; line-height: 1.1}
.hero .small {opacity: .8; font-size: .95rem}
.card {border: 1px solid rgba(128,128,128,.3); border-radius: 14px;
       padding: 14px 16px; margin-bottom: 8px}
.card b {font-size: 1.6rem; display: block}
</style>""", unsafe_allow_html=True)


def card(column, label, value, note=""):
    column.markdown(f'<div class="card">{label}<b>{value}</b><small>{note}</small></div>',
                    unsafe_allow_html=True)


def reading(name, value):
    if name == "WD":
        points = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
        return f"{value:.0f}° ({points[int((value + 22.5) // 45) % 8]})"
    digits = 0 if name in ("PM10", "RH") else 1
    return f"{value:.{digits}f} {UNITS[name]}"


@st.cache_resource
def sync_database(raw_modified):
    """Build or update the database from the saved response (needed online)."""
    create_table()
    raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    upsert_observations(parse(raw), source="openaq")


@st.cache_data
def load(db_modified):  # the argument reloads everything when the database changes
    data = get_observations(source="openaq")
    if data.empty:
        return data, None
    return data.asfreq("h"), latest_forecast("openaq")


def refresh():
    """Run the ingestion script; it keeps the old data if anything fails."""
    with st.spinner("Fetching from OpenAQ. This can take a few minutes..."):
        try:
            run = subprocess.run(
                [sys.executable, str(ROOT / "src" / "openaq.py")], cwd=ROOT,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=900,
            )
        except subprocess.TimeoutExpired:
            st.error("Refresh timed out, old data kept. Try again later.")
            return
    if run.returncode == 0:
        st.toast("Data refreshed.", icon="✅")
    else:
        lines = run.stderr.strip().splitlines()
        st.error("Refresh failed, old data kept. " + (lines[-1] if lines else ""))


title, button = st.columns([4, 1])
title.title("AQI-X")
title.caption("Patia, Bhubaneswar · Source: OpenAQ · All times IST")
can_refresh = bool(os.environ.get("OPENAQ_API_KEY"))  # only where a key is set
if can_refresh and button.button("↻ Refresh data", width="stretch"):
    refresh()
if can_refresh and RAW_PATH.exists():
    fetched = datetime.fromtimestamp(RAW_PATH.stat().st_mtime, IST)
    button.caption(f"Last fetch: {fetched:%d %b %Y, %H:%M}")

create_table()
if RAW_PATH.exists():
    sync_database(RAW_PATH.stat().st_mtime)
data, result = load(DB_PATH.stat().st_mtime)
if data.empty:
    st.info("No OpenAQ data yet.")
    st.stop()

now = pd.Timestamp(datetime.now(IST).replace(tzinfo=None))
latest = data.dropna(how="all").index[-1]
age = now - latest

if result["available"]:
    old = result["forecast_time"] < now
    st.markdown(f"""<div class="hero">
<div class="small">{"DELAYED FORECAST" if old else "NEXT-HOUR FORECAST"} · predicted PM2.5</div>
<div class="big">{result["pm25"]:.1f} <span style="font-size:1.4rem">µg/m³</span></div>
<div>for <b>{result["forecast_time"]:%d %b %Y, %H:%M}</b></div>
<div class="small">Model inputs end {result["inputs_end"]:%d %b, %H:%M} · Random Forest</div>
</div>""", unsafe_allow_html=True)
    if old:
        st.warning(f"**Delayed observations.** Latest Patia data is from {latest:%d %B %Y, %H:%M}. "
                   "This forecast uses past observations and does not describe current air quality.")
else:
    st.error(f"No forecast: {result['reason']}")

a, b = st.columns(2)
card(a, "Latest observation", f"{latest:%d %b, %H:%M}",
     f"Latest PM2.5: {data['PM2.5'].last_valid_index():%d %b, %H:%M}")
card(b, "Data age", f"{age.days} days {age.seconds // 3600} h")

if result["available"] and result["inputs_end"] < latest:
    st.caption(f"Why is the forecast older than the latest reading? Readings up to "
               f"{latest:%d %b, %H:%M} exist, but the hours after "
               f"{result['inputs_end']:%d %b, %H:%M} have too many gaps for the model.")

week = data.tail(24 * 7).rename_axis("Time").reset_index()


def chart(name, height):
    base = alt.Chart(week[["Time", name]].rename(columns={name: "value"}))
    mark = (base.mark_circle(color="#2bb3b3") if name == "WD"
            else base.mark_line(color="#2bb3b3"))
    st.altair_chart(mark.encode(
        x=alt.X("Time:T", title=None,
                axis=alt.Axis(format="%d %b", tickCount="day", labelOverlap=True)),
        tooltip=[alt.Tooltip("Time:T", format="%d %b, %H:%M"),
                 alt.Tooltip("value:Q", title=NAMES[name], format=".1f")],
        y=alt.Y("value:Q", title=f"{NAMES[name]} ({UNITS[name]})"),
    ).properties(height=height), width="stretch")


st.subheader("PM2.5: last 7 days of available data")
chart("PM2.5", 300)

st.subheader("PM10 and weather")
others = ["PM10", "AT", "RH", "WS", "WD"]
for column, name in zip(st.columns(5), others):
    seen = data[name].dropna()
    if len(seen):
        card(column, NAMES[name], reading(name, seen.iloc[-1]),
             f"{seen.index[-1]:%d %b, %H:%M}")
for tab, name in zip(st.tabs([NAMES[n] for n in others]), others):
    with tab:
        chart(name, 220)

st.subheader("Recent readings and coverage")
recent, coverage = st.tabs(["Last 24 hours", "Missing hours (7 days)"])
table = data.tail(24).iloc[::-1]
table = pd.DataFrame({
    "Time": table.index.strftime("%d %b, %H:%M"),
    **{f"{NAMES[n]} ({UNITS[n]})":
       ["—" if pd.isna(v) else f"{v:.2f}".rstrip("0").rstrip(".") for v in table[n]]
       for n in UNITS},
})
recent.dataframe(table, hide_index=True, width="stretch")
window = data.tail(24 * 7)
coverage.dataframe(pd.DataFrame({
    "Missing hours": window.isna().sum(),
    "Coverage %": (window.notna().mean() * 100).round(1),
}).rename(index=NAMES), width="stretch")

st.subheader("Historical validation performance (XKDR test dataset)")
for column, (label, value) in zip(st.columns(3),
                                  [("MAE", "3.45"), ("RMSE", "6.40"), ("R²", "0.853")]):
    card(column, label, value)
st.caption("Not independently evaluated on OpenAQ observations.")

st.divider()
st.subheader("Data sources & credits")
st.markdown("""
- **Historical training data:** [India Air Quality Database, XKDR Forum](https://airquality.xkdr.org/),
  [DOI 10.5281/zenodo.24869180](https://doi.org/10.5281/zenodo.24869180), CC BY 4.0.
- **Recent observations:** [OpenAQ](https://openaq.org/) ([API documentation](https://docs.openaq.org/)),
  station Patia, Bhubaneswar - OSPCB, location ID 3409508.
- **Monitoring authorities:** CPCB and OSPCB.
- **Model and software:** Random Forest, scikit-learn, pandas, NumPy, Streamlit, SQLite.
""")
st.caption("AQI-X is an independent educational and forecasting project. Its predictions are "
           "estimates of PM2.5 concentration and are not official AQI measurements or "
           "government-issued forecasts.")