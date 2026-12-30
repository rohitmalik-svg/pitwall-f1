import time
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
import requests
from sqlalchemy import create_engine, text

BASE_URL = "https://api.openf1.org/v1"
ROOT_DIR = Path(__file__).resolve().parent.parent

# Add more races here anytime (e.g., (2024, "Italy", "Race"), (2025, "Bahrain", "Race"))
RACES_TO_LOAD = [
    (2024, "Bahrain", "Race"),
    (2024, "United Kingdom", "Race"),
]


def load_env(env_path: Path) -> dict:
    config = {}
    if not env_path.exists():
        raise FileNotFoundError(f"Missing {env_path}. Create your .env file first.")
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        config[key.strip()] = value.strip().strip('"').strip("'")
    return config


def get_engine():
    cfg = load_env(ROOT_DIR / ".env")
    user = cfg["DB_USER"]
    password = quote_plus(cfg["DB_PASSWORD"])
    host = cfg.get("DB_HOST", "127.0.0.1")
    port = cfg.get("DB_PORT", "3306")
    db_name = cfg.get("DB_NAME", "pitwall_f1")
    url = f"mysql+pymysql://{user}:{password}@{host}:{port}/{db_name}"
    return create_engine(url, future=True)


def init_schema(engine):
    schema_sql = (ROOT_DIR / "sql" / "schema.sql").read_text(encoding="utf-8")
    statements = [s.strip() for s in schema_sql.split(";") if s.strip()]
    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))
    print("Schema verified in MySQL.")


def fetch_openf1(endpoint: str, params: dict) -> list:
    for attempt in range(3):
        time.sleep(0.5)  # Stay safely under OpenF1's free-tier rate limit
        res = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=30)
        if res.status_code == 404:
            return []
        if res.status_code == 429 and attempt < 2:
            time.sleep(2)
            continue
        res.raise_for_status()
        return res.json()
    return []


def load_race(engine, year: int, country_name: str, session_name: str):
    sessions_data = fetch_openf1(
        "sessions",
        {"year": year, "country_name": country_name, "session_name": session_name},
    )
    if not sessions_data:
        print(f"No session found for {year} {country_name} {session_name}. Skipping.")
        return

    session = sessions_data[0]
    session_key = session["session_key"]
    print(f"\nFetching {year} {country_name} {session_name} (session_key={session_key})...")

    drivers_raw = fetch_openf1("drivers", {"session_key": session_key})
    laps_raw = fetch_openf1("laps", {"session_key": session_key})
    stints_raw = fetch_openf1("stints", {"session_key": session_key})
    pits_raw = fetch_openf1("pit", {"session_key": session_key})

    sessions_df = pd.DataFrame([session]).reindex(
        columns=[
            "session_key", "meeting_key", "year",
            "country_name", "circuit_short_name", "session_name", "date_start",
        ]
    )

    drivers_df = (
        pd.DataFrame(drivers_raw)
        .reindex(columns=["session_key", "driver_number", "name_acronym", "full_name", "team_name", "team_colour"])
        .dropna(subset=["driver_number"])
        .drop_duplicates(subset=["session_key", "driver_number"])
    )

    laps_df = (
        pd.DataFrame(laps_raw)
        .reindex(
            columns=[
                "session_key", "driver_number", "lap_number", "lap_duration",
                "duration_sector_1", "duration_sector_2", "duration_sector_3",
                "i1_speed", "i2_speed", "st_speed", "is_pit_out_lap", "date_start",
            ]
        )
        .dropna(subset=["driver_number", "lap_number"])
        .drop_duplicates(subset=["session_key", "driver_number", "lap_number"])
    )
    laps_df["is_pit_out_lap"] = laps_df["is_pit_out_lap"].fillna(False).astype(int)

    stints_df = (
        pd.DataFrame(stints_raw)
        .reindex(
            columns=[
                "session_key", "driver_number", "stint_number",
                "compound", "lap_start", "lap_end", "tyre_age_at_start",
            ]
        )
        .dropna(subset=["driver_number", "stint_number"])
        .drop_duplicates(subset=["session_key", "driver_number", "stint_number"])
    )

    pits_df = (
        pd.DataFrame(pits_raw)
        .reindex(
            columns=[
                "session_key", "driver_number", "lap_number",
                "pit_duration", "lane_duration", "stop_duration", "date",
            ]
        )
        .dropna(subset=["driver_number", "lap_number"])
    )

    # Clear existing rows for this session_key so reruns never fail on duplicate keys
    with engine.begin() as conn:
        for table in ["pit_stops", "stints", "laps", "drivers", "sessions"]:
            conn.execute(text(f"DELETE FROM {table} WHERE session_key = :sk"), {"sk": session_key})

    sessions_df.to_sql("sessions", engine, if_exists="append", index=False)
    drivers_df.to_sql("drivers", engine, if_exists="append", index=False)
    laps_df.to_sql("laps", engine, if_exists="append", index=False, chunksize=500)
    stints_df.to_sql("stints", engine, if_exists="append", index=False)
    if not pits_df.empty:
        pits_df.to_sql("pit_stops", engine, if_exists="append", index=False)

    print(
        f"Loaded session {session_key}: "
        f"{len(drivers_df)} drivers | {len(laps_df)} laps | "
        f"{len(stints_df)} stints | {len(pits_df)} pit stops"
    )


if __name__ == "__main__":
    engine = get_engine()
    init_schema(engine)
    for year, country, sess in RACES_TO_LOAD:
        load_race(engine, year, country, sess)
    print("\nAll races loaded into pitwall_f1 successfully!")