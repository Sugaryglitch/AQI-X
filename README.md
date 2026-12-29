# AQI-X

**Next-hour PM2.5 forecasting for Patia, Bhubaneswar.**

AQI-X is an end-to-end machine learning application that forecasts hourly PM2.5 concentrations using historical air-quality data and recent observations from OpenAQ.

**Live application:** https://aqi-x-sugaryglitch.streamlit.app/

> AQI-X predicts PM2.5 concentration (µg/m³), not the official Air Quality Index (AQI). It is an independent forecasting application, not a government monitoring or forecasting service.

## Model Performance

The deployed Random Forest model was evaluated on a chronological test set using 3,129 common timestamps shared by all three models.

| Metric | Random Forest |
|---|---:|
| MAE | **3.4834 µg/m³** |
| RMSE | **6.6007 µg/m³** |
| R² | **0.8581** |

The model was compared against Persistence and LSTM baselines. Random Forest achieved the lowest test MAE and RMSE and the highest R² among the three.

## Features

- Next-hour PM2.5 concentration forecasting.
- Recent hourly observations retrieved from OpenAQ.
- Random Forest regression with engineered time-series features.
- Historical model evaluation against Persistence and LSTM baselines.
- SQLite-based observation storage.
- Automated daily data ingestion using GitHub Actions.
- Data freshness monitoring and delayed-feed warnings.
- Explicit forecast timestamps and fallback to the latest valid input window.

## System Architecture

```text
             Historical XKDR Dataset
                       |
                       v
              Data Preprocessing
                       |
                       v
             Feature Engineering
                       |
                       v
             Model Training
                       |
                       v
             Random Forest Model
                       |
                       v
              Saved Artifacts
                       |
                       |
                       v
OpenAQ API ---> Data Ingestion ---> SQLite Database
                                         |
                                         v
                                  Recent Observations
                                         |
                                         v
                                  Feature Generation
                                         |
                                         v
                                  Random Forest
                                         |
                                         v
                                  Next-hour PM2.5
                                         |
                                         v
                                  Streamlit Dashboard
```

The model is trained and evaluated using historical XKDR data. The deployed application uses recent OpenAQ observations as input for live inference.

## Data Sources

### Historical training data

- **Source:** India Air Quality Database, XKDR Forum.
- **Location:** Patia, Bhubaneswar.
- **Coverage:** October 2023 to November 2026.
- **Frequency:** Hourly observations.

The historical dataset was used for preprocessing, feature engineering, model training, validation and testing.

Dataset reference: [India Air Quality Database](https://doi.org/10.5281/zenodo.24869180)

Attribution: XKDR Forum, licensed under CC BY 4.0.

### Recent observations

- **Source:** OpenAQ API v3.
- **Station:** Patia, Bhubaneswar - OSPCB.
- **Purpose:** Recent observations used as inference input by the deployed application.

The application retrieves hourly PM2.5, PM10, temperature, relative humidity, wind speed and wind direction observations.

Recent observations are stored separately from the historical training dataset.

## Data Preprocessing

The historical dataset was converted into a wide-format hourly time series, with one row per timestamp and separate columns for each parameter.

Preprocessing included:

- Chronological sorting and hourly reindexing.
- Timestamp, column and numerical-data validation.
- Identification of missing observations and shared data gaps.
- A chronological 70:15:15 train-validation-test split.
- Causal forward filling, limited to two consecutive hours.
- Missingness indicators for unresolved observations.
- Cyclical encoding of wind direction using sine and cosine transformations.

The preprocessing pipeline was fitted using training data only. The target PM2.5 values were never imputed.

## Forecasting Methodology

### Forecast configuration

| Parameter | Configuration |
|---|---|
| Target | PM2.5 |
| Forecast horizon | 1 hour |
| Input sequence | 24 hours |
| Maximum forward fill | 2 hours |
| Primary model | Random Forest |
| Raw input variables | 6 |

### Random Forest

The deployed Random Forest model uses 21 engineered features derived from historical observations.

Feature engineering includes:

- PM2.5 lag values at 1, 2, 3, 6, 12 and 24 hours.
- PM10 lag values at 1, 3, 6 and 24 hours.
- Rolling PM2.5 means and standard deviations over 3, 6 and 24 hours.
- Temperature, relative humidity and wind speed.
- Cyclical wind-direction features.

All time-dependent features are constructed using past observations to avoid using future information.

A scikit-learn Pipeline combines median imputation and Random Forest regression.

Hyperparameter tuning was performed using GridSearchCV with three-fold TimeSeriesSplit cross-validation.

**Selected hyperparameters:**

| Parameter | Value |
|---|---|
| n_estimators | 150 |
| max_depth | 20 |
| min_samples_leaf | 3 |
| max_features | 0.8 |

### LSTM comparison

An LSTM model was also developed and evaluated.

- Input: 24-hour sequences.
- Architecture: LSTM layer, Dropout, Dense layer and output layer.
- Seven configurations were compared using validation MAE.
- StandardScaler was fitted using training data only.
- Early stopping and learning-rate reduction were used during training.

The selected configuration was LSTM with 64 units and 0.15 dropout.

The LSTM is included as an experimental comparison model. The deployed dashboard currently uses Random Forest.

## Model Evaluation

Models were compared against a Persistence baseline, where the next-hour PM2.5 prediction is the previous hour's observed PM2.5 value.

The chronological test set covered May 2026 to November 2026.

To ensure a fair comparison, all three models were evaluated on the same 3,129 timestamps.

### Test-set performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence | 3.5310 | 6.9075 | 0.8445 |
| **Random Forest** | **3.4834** | **6.6007** | **0.8581** |
| LSTM | 3.5136 | 8.6598 | 0.7557 |

*MAE and RMSE are measured in µg/m³. Lower values are better. Higher R² is better.*

Random Forest achieved the lowest test MAE and RMSE and the highest R² among the three models.

### Validation performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence | 6.2215 | 10.4193 | 0.9247 |
| Random Forest | 5.6717 | 9.3485 | 0.9394 |
| LSTM | **5.3339** | **8.6671** | **0.9479** |

The LSTM performed better on validation, but its test performance was weaker. This highlights the importance of chronological evaluation and comparison on unseen observations.

### Evaluation Plots

The repository includes the following visualizations generated during test-set evaluation:

- [Full test predictions](plots/test_predictions_full.png)
- [Zoomed test predictions](plots/test_predictions_zoomed.png)
- [Test residual distribution](plots/test_residual_distribution.png)

These plots provide a closer look at actual versus predicted concentrations and the distribution of model prediction errors.

## Live Inference and Data Pipeline

The deployed application uses OpenAQ observations rather than the historical XKDR dataset for inference.

The inference process is:

1. Retrieve recent hourly observations from OpenAQ.
2. Validate and parse the incoming records.
3. Store observations in SQLite.
4. Identify the newest complete input window.
5. Apply the saved preprocessing and feature-engineering pipeline.
6. Generate the next-hour PM2.5 prediction using the saved Random Forest model.
7. Display the prediction and its timestamp in the Streamlit dashboard.

The forecasting pipeline requires a sufficiently complete input window. It does not blindly generate predictions from incomplete or invalid observations.

When newer observations are insufficient, the application retains the latest valid forecast and clearly indicates its timestamp and the delayed data status.

## Automated Data Ingestion

GitHub Actions automates the retrieval of recent OpenAQ observations.

- Scheduled execution: Daily at 06:00 IST.
- Manual execution: Available through GitHub Actions workflow dispatch.
- API authentication: GitHub repository secret `OPENAQ_API_KEY`.
- Updated raw observations are committed to the repository only when changes are detected.

The ingestion workflow uses Python 3.11 and runs independently of the model inference application.

## Project Structure

```text
AQI-X/
│
├── .github/
│   └── workflows/
│       └── update-openaq.yml
│
├── .streamlit/
│   └── config.toml
│
├── artifacts/
│   ├── config.json
│   ├── feature_preprocessor.pkl
│   ├── random_forest_pipeline.joblib
│   ├── lstm_model.keras
│   └── lstm_scaler.joblib
│
├── data/
│   ├── bhubaneswar_aqi_complete.csv
│   └── openaq_raw.json
│
├── notebook/
│   └── AQI-X_PM2.5_Forecasting.ipynb
│
├── plots/
│   ├── test_predictions_full.png
│   ├── test_predictions_zoomed.png
│   └── test_residual_distribution.png
│
├── src/
│   ├── app.py
│   ├── database.py
│   ├── forecast.py
│   └── openaq.py
│
└── requirements.txt
```

## Installation and Local Execution

### Prerequisites

- Python 3.13
- Git

### Clone the repository

```bash
git clone https://github.com/Sugaryglitch/AQI-X.git
cd AQI-X
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run src/app.py
```

The application will open in your browser.

### OpenAQ API configuration

For manual data ingestion, set the `OPENAQ_API_KEY` environment variable.

**Windows PowerShell:**

```powershell
$env:OPENAQ_API_KEY="your_api_key"
python src/openaq.py
```

To process the previously saved API response without making a new request:

```powershell
python src/openaq.py --saved
```

## Deployment

The application is deployed using Streamlit Community Cloud and connected to the GitHub repository.

The deployment uses Python 3.13 and the pinned dependencies in `requirements.txt`.

Automated observation updates are handled separately through GitHub Actions.

## Limitations

- Forecasts are specific to the Patia monitoring station and may not represent air quality across all of Bhubaneswar.
- Model evaluation uses historical XKDR observations. Live OpenAQ inference is not equivalent to independent validation on a separately labelled live dataset.
- Prediction reliability depends on the availability and quality of recent sensor observations.
- Missing or delayed sensor data can prevent the application from generating a fresh forecast.
- The output is a PM2.5 concentration estimate, not an official AQI measurement or government-issued forecast.
- Model performance may change with seasonal patterns, sensor conditions and changes in the underlying data distribution.

## Acknowledgements

- XKDR Forum for the historical India Air Quality Database.
- OpenAQ for access to recent air-quality observations.
- Open-source contributors and maintainers of the Python, scikit-learn and Streamlit ecosystem.