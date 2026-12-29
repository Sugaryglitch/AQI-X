"""Next-hour PM2.5 forecast from the SQLite database and the saved artifacts.

Run from the project root:
    python src/forecast.py           newest OpenAQ forecast
    python src/forecast.py --xkdr    newest XKDR (historical) forecast
    python src/forecast.py --check   compare with validate_model.py's predictions
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from database import ROOT, get_latest_window, get_observations

ARTIFACTS = ROOT / "artifacts"
WINDOW_HOURS = 26  # 24 used by the features + 2 for forward fill
IST = timezone(timedelta(hours=5, minutes=30))


@lru_cache(maxsize=1)
def load_artifacts():
    with open(ARTIFACTS / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    preprocessor = joblib.load(ARTIFACTS / "feature_preprocessor.pkl")
    model = joblib.load(ARTIFACTS / "random_forest_pipeline.joblib")
    if list(model.feature_names_in_) != config["rf_input_features"]:
        raise ValueError("Model and config.json disagree on feature order")
    return config, preprocessor, model


def build_features(window):
    """One row of the 21 features for the hour after the window ends."""
    config, preprocessor, _ = load_artifacts()
    target_time = window.index[-1] + pd.Timedelta(hours=1)

    data = preprocessor.transform(window[config["raw_features"]])
    data.loc[target_time] = np.nan  # empty row for the hour being forecast

    features = pd.DataFrame(index=data.index)
    for lag in [1, 2, 3, 6, 12, 24]:
        features[f"PM2.5_lag_{lag}"] = data["PM2.5"].shift(lag)
    for lag in [1, 3, 6, 24]:
        features[f"PM10_lag_{lag}"] = data["PM10"].shift(lag)

    past_pm25 = data["PM2.5"].shift(1)
    for size in [3, 6, 24]:
        rolling = past_pm25.rolling(size, min_periods=size)
        features[f"PM2.5_roll_mean_{size}"] = rolling.mean()
        features[f"PM2.5_roll_std_{size}"] = rolling.std()

    for column in ["AT", "RH", "WS", "WD_sin", "WD_cos"]:
        features[column] = data[column].shift(1)

    return features.loc[[target_time], config["rf_input_features"]]


def forecast(window=None):
    """Return a forecast, or the reason why there is none."""
    if window is None:
        window = get_latest_window(WINDOW_HOURS)
    if len(window) < WINDOW_HOURS:
        return {"available": False, "reason": "Not enough history"}

    features = build_features(window)
    target_time = features.index[0]
    result = {
        "latest_observation": window.index[-1],
        "forecast_time": target_time,
        # "delayed" = the forecast hour has already passed in India
        "delayed": target_time < pd.Timestamp(datetime.now(IST).replace(tzinfo=None)),
    }

    missing = features.columns[features.iloc[0].isna()].tolist()
    if missing:
        reason = "Missing inputs: " + ", ".join(missing)
        return {**result, "available": False, "reason": reason}

    value = float(load_artifacts()[2].predict(features)[0])
    return {**result, "available": True, "pm25": value}


def latest_forecast(source="openaq"):
    """Forecast from the newest complete window stored for one source."""
    data = get_observations(source=source)
    if data.empty:
        return {"available": False, "reason": f"No {source} data in the database"}
    data = data.asfreq("h")
    latest_reading = data.dropna(how="all").index[-1]

    for end in range(len(data), WINDOW_HOURS - 1, -1):
        window = data.iloc[end - WINDOW_HOURS:end]
        if build_features(window).notna().all(axis=None):
            return {"source": source, "latest_reading": latest_reading,
                    "inputs_end": window.index[-1], **forecast(window)}

    return {"available": False, "source": source, "latest_reading": latest_reading,
            "reason": "No complete input window"}


def check():
    """Database -> forecast, hour by hour, against the validated predictions."""
    expected = pd.read_csv(
        ROOT / "validation" / "rf_test_predictions_local.csv",
        index_col="timestamp",
        parse_dates=True,
    )["Random Forest"]
    history = get_observations()

    rows = []
    for time in expected.index:
        end = history.index.get_loc(time)
        row = build_features(history.iloc[end - WINDOW_HOURS:end])
        if row.notna().all(axis=None):
            rows.append(row)

    features = pd.concat(rows)
    predictions = load_artifacts()[2].predict(features)
    difference = np.abs(predictions - expected.loc[features.index].to_numpy()).max()

    print(f"Test hours: {len(expected)}")
    print(f"Forecast made: {len(features)}")
    print(f"Refused (missing inputs): {len(expected) - len(features)}")
    print(f"Largest difference: {difference:.10f}")
    print("FORECAST CHECK PASSED." if difference < 1e-6 else "FORECAST CHECK FAILED.")


def main():
    if "--check" in sys.argv:
        check()
        return
    source = "xkdr" if "--xkdr" in sys.argv else "openaq"
    result = latest_forecast(source)
    result.pop("latest_observation", None)  # same as inputs_end
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()