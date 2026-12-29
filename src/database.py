"""SQLite storage for AQI-X hourly observations (timestamps are IST)."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "bhubaneswar_aqi_complete.csv"
DB_PATH = ROOT / "data" / "aqi_x.db"

STATION_ID = "site_5943"
TABLE = "hourly_observations"
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
STATIONS = {"xkdr": STATION_ID, "openaq": "3409508"}  # source -> station ID

# Model column name -> database column name (order matches config.json)
COLUMNS = {
    "PM2.5": "pm25",
    "PM10": "pm10",
    "AT": "air_temperature",
    "RH": "relative_humidity",
    "WS": "wind_speed",
    "WD": "wind_direction",
}


def connect(db_path=DB_PATH):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(db_path)


def _schema():
    values = ", ".join(f"{name} REAL" for name in COLUMNS.values())
    return (
        f"CREATE TABLE IF NOT EXISTS {TABLE} (source TEXT NOT NULL, "
        f"station_id TEXT NOT NULL, timestamp TEXT NOT NULL, {values}, "
        "PRIMARY KEY (source, station_id, timestamp))"
    )


def backup(db_path=DB_PATH):
    """Copy the database next to itself before changing its layout."""
    target = Path(db_path).with_name(
        f"aqi_x_backup_{pd.Timestamp.now():%Y%m%d_%H%M%S}.db"
    )
    with closing(connect(db_path)) as old, closing(sqlite3.connect(target)) as new:
        old.backup(new)
    return target


def create_table(db_path=DB_PATH):
    """Create the table, migrating the old layout (no source column) if found."""
    with closing(connect(db_path)) as conn:
        columns = [row[1] for row in conn.execute(f"PRAGMA table_info({TABLE})")]
    if not columns or "source" in columns:
        with closing(connect(db_path)) as conn, conn:
            conn.execute(_schema())
        return

    print(f"Old layout found. Backup saved to {backup(db_path)}")
    names = ", ".join(COLUMNS.values())
    with closing(connect(db_path)) as conn:
        conn.isolation_level = None  # manage one all-or-nothing transaction
        conn.execute("BEGIN")
        try:
            conn.execute(f"ALTER TABLE {TABLE} RENAME TO old_observations")
            conn.execute(_schema())
            conn.execute(
                f"INSERT INTO {TABLE} (source, station_id, timestamp, {names}) "
                f"SELECT 'xkdr', station_id, timestamp, {names} FROM old_observations"
            )
            conn.execute("DROP TABLE old_observations")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    print("Migration complete: existing rows are labelled 'xkdr'.")


def read_csv_as_hourly(csv_path=CSV_PATH):
    """Long CSV -> one row per hour, exactly as the notebook prepares it."""
    df = pd.read_csv(csv_path)

    if set(df["station_id"]) != {STATION_ID}:
        raise ValueError(f"Expected only station {STATION_ID}")
    if df.duplicated(["period_start", "parameter_name"]).any():
        raise ValueError("Duplicate hour/parameter rows in CSV")

    wide = df.pivot_table(index="period_start", columns="parameter_name", values="mean")
    wide.index = pd.to_datetime(wide.index, format="%d-%m-%Y %H:%M")
    wide = wide.sort_index().asfreq("h")  # adds missing hours as empty rows
    return wide[list(COLUMNS)]


def upsert_observations(hourly, db_path=DB_PATH, source="xkdr"):
    """Insert or update hourly rows.

    OpenAQ rows mirror the latest response, so a withdrawn value becomes NULL.
    For XKDR history, a missing new value keeps the stored one.
    """
    names = list(COLUMNS.values())
    placeholders = ", ".join("?" * (len(names) + 3))
    keep = "excluded.{n}" if source == "openaq" else "COALESCE(excluded.{n}, {n})"
    updates = ", ".join(f"{n} = {keep.format(n=n)}" for n in names)
    sql = (
        f"INSERT INTO {TABLE} (source, station_id, timestamp, {', '.join(names)}) "
        f"VALUES ({placeholders}) "
        f"ON CONFLICT(source, station_id, timestamp) DO UPDATE SET {updates}"
    )
    rows = [
        (source, STATIONS[source], time.strftime(TIME_FORMAT),
         *(None if pd.isna(v) else float(v) for v in values))
        for time, values in zip(hourly.index, hourly[list(COLUMNS)].to_numpy())
    ]
    with closing(connect(db_path)) as conn, conn:  # one transaction
        conn.executemany(sql, rows)
    return len(rows)


def _to_model_frame(rows):
    """Database rows -> DataFrame with the model's column names and NaN gaps."""
    frame = pd.DataFrame(rows, columns=["timestamp", *COLUMNS])
    frame.index = pd.to_datetime(frame.pop("timestamp"), format=TIME_FORMAT)
    frame.index.name = "period_start"
    return frame.astype(float)


def get_observations(db_path=DB_PATH, source="xkdr"):
    """All stored hours from one source, oldest first."""
    names = ", ".join(COLUMNS.values())
    with closing(connect(db_path)) as conn:
        rows = conn.execute(
            f"SELECT timestamp, {names} FROM {TABLE} "
            "WHERE source = ? AND station_id = ? ORDER BY timestamp",
            (source, STATIONS[source]),
        ).fetchall()
    return _to_model_frame(rows)


def get_latest_window(hours=26, db_path=DB_PATH, source="xkdr"):
    """The last `hours` clock hours, ending at the newest hour that has any reading.

    26 = the 24 hours the features use + 2 for the notebook's forward fill.
    """
    names = list(COLUMNS.values())
    has_reading = " OR ".join(f"{n} IS NOT NULL" for n in names)
    with closing(connect(db_path)) as conn:
        newest = conn.execute(
            f"SELECT MAX(timestamp) FROM {TABLE} "
            f"WHERE source = ? AND station_id = ? AND ({has_reading})",
            (source, STATIONS[source]),
        ).fetchone()[0]
        if newest is None:
            return _to_model_frame([])
        end = pd.Timestamp(newest)
        start = end - pd.Timedelta(hours=hours - 1)
        rows = conn.execute(
            f"SELECT timestamp, {', '.join(names)} FROM {TABLE} "
            "WHERE source = ? AND station_id = ? "
            "AND timestamp BETWEEN ? AND ? ORDER BY timestamp",
            (source, STATIONS[source], start.strftime(TIME_FORMAT), end.strftime(TIME_FORMAT)),
        ).fetchall()
    grid = pd.date_range(start, end, freq="h", name="period_start")
    return _to_model_frame(rows).reindex(grid)


def main():
    """Import the historical CSV and check that nothing changed on the way."""
    create_table()
    history = read_csv_as_hourly()
    upsert_observations(history)

    stored = get_observations().loc[history.index]
    pd.testing.assert_frame_equal(
        stored, history, check_names=False, check_freq=False, check_index_type=False
    )
    latest = get_latest_window()

    print(f"Database: {DB_PATH}")
    print(f"Historical hours verified: {len(stored)}")
    print(f"Range: {history.index[0]} to {history.index[-1]}")
    print(f"Missing PM2.5 kept as NULL: {int(stored['PM2.5'].isna().sum())}")
    print(f"Latest window: {len(latest)} rows ending {latest.index[-1]}")
    print("DATABASE CHECK PASSED.")


if __name__ == "__main__":
    main()