import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------
# 1. Load configuration and saved artifacts
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

df = pd.read_csv(ROOT / "data" / "bhubaneswar_aqi_complete.csv")

with open(ROOT / "artifacts" / "config.json", encoding="utf-8") as f:
    config = json.load(f)

preprocessor = joblib.load(ROOT / "artifacts" / "feature_preprocessor.pkl")
rf_pipeline = joblib.load(ROOT / "artifacts" / "random_forest_pipeline.joblib")

TARGET = config["target"]
RAW_FEATURES = config["raw_features"]
RF_FEATURES = config["rf_input_features"]

print("Artifacts loaded.")

# --------------------------------------------------
# 2. Reproduce notebook data preparation
# --------------------------------------------------

wide_df = df.pivot_table(
    index="period_start",
    columns="parameter_name",
    values="mean"
).reset_index()

wide_df.columns.name = None

wide_df["period_start"] = pd.to_datetime(
    wide_df["period_start"],
    format="%d-%m-%Y %H:%M"
)

wide_df = wide_df.sort_values("period_start").reset_index(drop=True)
wide_df = wide_df.set_index("period_start")

full_hourly_index = pd.date_range(
    start=wide_df.index.min(),
    end=wide_df.index.max(),
    freq="h"
)

wide_df = wide_df.reindex(full_hourly_index)
wide_df.index.name = "period_start"

raw_df = wide_df.copy(deep=True)

raw_df = raw_df[RAW_FEATURES].copy()

assert isinstance(raw_df.index, pd.DatetimeIndex)
assert raw_df.index.is_unique
assert raw_df.index.is_monotonic_increasing

print("\nRaw dataset:", raw_df.shape)
print("Date range:", raw_df.index.min(), "to", raw_df.index.max())

# --------------------------------------------------
# 3. Reproduce chronological split
# --------------------------------------------------

n = len(raw_df)

train_end_pos = int(n * 0.70)
val_end_pos = int(n * 0.85)

train_end_time = raw_df.index[train_end_pos - 1]
val_end_time = raw_df.index[val_end_pos - 1]

train_mask = raw_df.index <= train_end_time

val_mask = (
    (raw_df.index > train_end_time) &
    (raw_df.index <= val_end_time)
)

test_mask = raw_df.index > val_end_time

print("\nSplit sizes:")
print("Train:", train_mask.sum())
print("Validation:", val_mask.sum())
print("Test:", test_mask.sum())

# --------------------------------------------------
# 4. Apply saved preprocessing pipeline
# --------------------------------------------------

all_features = preprocessor.transform(raw_df)

print("\nPreprocessed shape:", all_features.shape)
print("Preprocessed columns:", list(all_features.columns))

# --------------------------------------------------
# 5. Recreate exact RF feature engineering
# --------------------------------------------------

rf_features = pd.DataFrame(index=raw_df.index)

for lag in [1, 2, 3, 6, 12, 24]:
    rf_features[f"PM2.5_lag_{lag}"] = (
        all_features["PM2.5"].shift(lag)
    )

for lag in [1, 3, 6, 24]:
    rf_features[f"PM10_lag_{lag}"] = (
        all_features["PM10"].shift(lag)
    )

past_pm25 = all_features["PM2.5"].shift(1)

for window in [3, 6, 24]:
    rolling = past_pm25.rolling(
        window,
        min_periods=window
    )

    rf_features[f"PM2.5_roll_mean_{window}"] = rolling.mean()
    rf_features[f"PM2.5_roll_std_{window}"] = rolling.std()

for col in ["AT", "RH", "WS", "WD_sin", "WD_cos"]:
    rf_features[col] = all_features[col].shift(1)

rf_target = raw_df[TARGET].copy()

assert list(rf_features.columns) == RF_FEATURES
assert list(rf_pipeline.feature_names_in_) == RF_FEATURES

print("\nRF feature shape:", rf_features.shape)
print("RF feature order verified:", True)

# --------------------------------------------------
# 6. Select test samples and predict
# --------------------------------------------------

valid_test = test_mask & rf_target.notna()

X_test = rf_features.loc[valid_test]
y_test = rf_target.loc[valid_test]

predictions = rf_pipeline.predict(X_test)

# --------------------------------------------------
# 7. Evaluate
# --------------------------------------------------

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nLOCAL RANDOM FOREST TEST RESULTS")
print("--------------------------------")
print("Test samples:", len(y_test))
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2:   {r2:.4f}")

# --------------------------------------------------
# 8. Save local predictions for future comparison
# --------------------------------------------------

output_dir = ROOT / "validation"
output_dir.mkdir(exist_ok=True)

result = pd.DataFrame({
    "Actual": y_test,
    "Random Forest": predictions
}, index=y_test.index)

result.index.name = "timestamp"

output_path = output_dir / "rf_test_predictions_local.csv"
result.to_csv(output_path)

print("\nSaved predictions to:", output_path)
print("\nVALIDATION SCRIPT COMPLETED.")

# --------------------------------------------------
# 9. Reproduce notebook's common test timestamps
# --------------------------------------------------

sequence_length = config["sequence_length"]

valid_lstm_timestamps = []

for i in range(sequence_length, len(all_features)):
    X_window = all_features.iloc[i-sequence_length:i]
    y_target = rf_target.iloc[i]

    if X_window.isna().any().any():
        continue

    if pd.isna(y_target):
        continue

    valid_lstm_timestamps.append(all_features.index[i])

valid_lstm_timestamps = pd.DatetimeIndex(valid_lstm_timestamps)

persistence = raw_df[TARGET].shift(1)

common = valid_lstm_timestamps.intersection(X_test.index)
common = common[persistence.loc[common].notna()]

rf_series = pd.Series(predictions, index=X_test.index)

common_actual = raw_df.loc[common, TARGET]
common_rf = rf_series.loc[common]

print("\nNOTEBOOK-STYLE COMMON TEST EVALUATION")
print("-------------------------------------")
print("Common timestamps:", len(common))
print(f"MAE:  {mean_absolute_error(common_actual, common_rf):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(common_actual, common_rf)):.4f}")
print(f"R2:   {r2_score(common_actual, common_rf):.4f}")