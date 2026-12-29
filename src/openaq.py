"""Fetch recent OpenAQ hourly data, check it, and store it as source "openaq".

Run from the project root (needs the OPENAQ_API_KEY environment variable):
    python src/openaq.py
    python src/openaq.py --saved       (re-use the saved response, no key)
    python src/openaq.py --ingest-only (skip the forecast diagnostic)
"""

import json
import os
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from database import ROOT, create_table, get_observations, upsert_observations
from forecast import WINDOW_HOURS, build_features

BASE_URL = "https://api.openaq.org/v3"
SENSORS = {
    "PM2.5": 12238549, "PM10": 12238548, "AT": 12238552,
    "RH": 12238550, "WS": 14341635, "WD": 14341634,
}
START = "2026-10-25T00:00:00Z"  # overlaps the XKDR data, so values can be compared
PAGE_SIZE = 1000
UNITS = {"PM2.5": "µg/m³", "PM10": "µg/m³", "AT": "c",
         "RH": "%", "WS": "m/s", "WD": "deg"}
RAW_PATH = ROOT / "data" / "openaq_raw.json"


def get_json(url, key, tries=3):
    request = Request(url, headers={"X-API-Key": key, "User-Agent": "AQI-X/1.0"})
    for attempt in range(1, tries + 1):
        try:
            with urlopen(request, timeout=60) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code != 429 and error.code < 500 or attempt == tries:
                raise SystemExit(f"OpenAQ error {error.code}. Saved data unchanged.")
        except (URLError, TimeoutError) as error:
            if attempt == tries:
                raise SystemExit(f"Cannot reach OpenAQ ({error}). Saved data unchanged.")
        time.sleep(20 * attempt)  # rate limit or temporary fault


def fetch_sensor(sensor_id, key, end):
    """All hourly rows for one sensor, following every page."""
    rows, page = [], 1
    while True:
        query = urlencode({"datetime_from": START, "datetime_to": end,
                           "limit": PAGE_SIZE, "page": page})
        results = get_json(f"{BASE_URL}/sensors/{sensor_id}/hours?{query}", key)["results"]
        rows += results
        if len(results) < PAGE_SIZE:
            return rows
        page += 1
        time.sleep(1)


def parse(raw):
    """Check units and contents, then build one row per hour."""
    for name, unit in UNITS.items():
        if not raw.get(name):
            raise SystemExit(f"No {name} data returned. Saved data unchanged.")
        found = {row["parameter"]["units"] for row in raw[name]}
        if found != {unit}:
            raise SystemExit(f"Unexpected {name} units {found}. Saved data unchanged.")
    data = pd.DataFrame({name: to_series(raw[name]) for name in SENSORS})
    return data.sort_index().asfreq("h")  # missing hours become NaN, never zero


def check_not_older(data):
    """Refuse a response that ends before the saved one."""
    if RAW_PATH.exists():
        old = parse(json.loads(RAW_PATH.read_text(encoding="utf-8")))
        if data.index[-1] < old.index[-1]:
            raise SystemExit("New response is older than the saved one. Kept the saved one.")


def save_raw(raw):
    """Write to a temporary file first, so a crash cannot leave half a file."""
    temporary = RAW_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(raw), encoding="utf-8")
    temporary.replace(RAW_PATH)


def to_series(rows):
    """Hourly rows -> values indexed by the hour's start in IST."""
    values = {}
    for row in rows:
        start = pd.Timestamp(row["period"]["datetimeFrom"]["utc"])
        hour = start.tz_convert("Asia/Kolkata").tz_localize(None)
        if hour in values:
            raise ValueError(f"Duplicate hour from OpenAQ: {hour}")
        values[hour] = np.nan if row["value"] is None else float(row["value"])
    return pd.Series(values, dtype=float).sort_index()


def report(data):
    print("\nCOVERAGE (times are IST, start of each hour)")
    for name in data.columns:
        seen = data[name].dropna()
        if seen.empty:
            print(f"  {name:6} NO DATA")
            continue
        missing = data[name].isna()
        longest = missing.groupby((~missing).cumsum()).sum().max()
        print(f"  {name:6} latest {seen.index[-1]}  observed {len(seen)}"
              f"  missing {missing.sum()}  longest gap {longest} h")


def compare_with_xkdr(data):
    """Check values and hour alignment against the XKDR training data."""
    xkdr = get_observations()
    print("\nMATCH WITH XKDR (share of overlapping hours within 0.05)")
    for shift in (-1, 0, 1):
        moved = data.shift(shift, freq="h")
        scores = []
        for name in data.columns:
            both = pd.concat([moved[name], xkdr[name]], axis=1, join="inner").dropna()
            if len(both):
                close = (both.iloc[:, 0] - both.iloc[:, 1]).abs() <= 0.05
                scores.append(f"{name} {close.mean():.0%} of {len(both)}")
        print(f"  shift {shift:+d} h: " + ", ".join(scores))


def latest_valid_window(data):
    """Newest hour for which all 21 model inputs exist."""
    for end in range(len(data), WINDOW_HOURS - 1, -1):
        window = data.iloc[end - WINDOW_HOURS:end]
        if build_features(window).notna().all(axis=None):
            return window.index[-1]
    return None


def main():
    if "--saved" in sys.argv:
        raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
        data = parse(raw)
    else:
        key = os.environ.get("OPENAQ_API_KEY")
        if not key:
            raise SystemExit("OPENAQ_API_KEY is not set")
        end = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        raw = {name: fetch_sensor(number, key, end) for name, number in SENSORS.items()}
        data = parse(raw)
        check_not_older(data)

    create_table()
    old = get_observations(source="openaq")
    withdrawn = 0
    if not old.empty:
        new = data.reindex(index=old.index.intersection(data.index), columns=old.columns)
        withdrawn = int((old.loc[new.index].notna() & new.isna()).sum().sum())
    upsert_observations(data, source="openaq")
    if "--saved" not in sys.argv:
        save_raw(raw)  # only after the database write succeeded
    if withdrawn:
        print(f"Warning: {withdrawn} stored values are now missing at OpenAQ.")
    stored = get_observations(source="openaq")
    print(f"Stored OpenAQ hours: {len(stored)}")
    print(f"Hours with all six values: {len(data.dropna())}")

    report(data)
    compare_with_xkdr(data)

    if "--ingest-only" not in sys.argv:
        last = latest_valid_window(data)
        print("\nNewest complete input window ends:", last)
        if last is not None:
            print("It could forecast:", last + pd.Timedelta(hours=1))
    else:
        print("\nForecast-window diagnostic skipped (--ingest-only).")


if __name__ == "__main__":
    main()