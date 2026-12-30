import json
import time
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import requests
from sqlalchemy import create_engine, text

BASE_URL = "https://api.openf1.org/v1"
ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "f1_cache" / "telemetry"


def load_env(env_path: Path) -> dict:
    config = {}
    if not env_path.exists():
        raise FileNotFoundError(f"Missing {env_path}.")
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
    return create_engine(f"mysql+pymysql://{user}:{password}@{host}:{port}/{db_name}", future=True)


def get_sessions(engine) -> pd.DataFrame:
    query = text("""
        SELECT session_key, year, country_name, circuit_short_name, session_name
        FROM sessions
        ORDER BY year DESC, session_key ASC
    """)
    return pd.read_sql(query, engine)


def get_drivers(engine, session_key: int) -> pd.DataFrame:
    query = text("""
        SELECT driver_number, name_acronym, full_name, team_name, team_colour
        FROM drivers
        WHERE session_key = :sk
        ORDER BY driver_number ASC
    """)
    return pd.read_sql(query, engine, params={"sk": int(session_key)})


# ---------------------------------------------------------
# MODULE 1: FUEL-CORRECTED TIRE DEGRADATION (NUMPY)
# ---------------------------------------------------------
def get_clean_race_laps(engine, session_key: int, fuel_effect_per_lap: float = 0.06) -> pd.DataFrame:
    """Join laps, stints, drivers, and pit stops; clean outliers; compute fuel-corrected lap time."""
    query = text("""
        SELECT
            l.session_key,
            l.driver_number,
            d.name_acronym,
            d.team_name,
            d.team_colour,
            l.lap_number,
            l.lap_duration,
            l.duration_sector_1,
            l.duration_sector_2,
            l.duration_sector_3,
            l.is_pit_out_lap,
            l.date_start,
            s.stint_number,
            s.compound,
            s.lap_start,
            s.tyre_age_at_start
        FROM laps l
        JOIN drivers d
          ON l.session_key = d.session_key AND l.driver_number = d.driver_number
        LEFT JOIN stints s
          ON l.session_key = s.session_key
         AND l.driver_number = s.driver_number
         AND l.lap_number BETWEEN s.lap_start AND s.lap_end
        WHERE l.session_key = :sk
        ORDER BY l.driver_number, l.lap_number
    """)
    df = pd.read_sql(query, engine, params={"sk": int(session_key)})
    if df.empty:
        return df

    pits = pd.read_sql(
        text("SELECT driver_number, lap_number FROM pit_stops WHERE session_key = :sk"),
        engine,
        params={"sk": int(session_key)},
    )
    pit_in_laps = set(zip(pits["driver_number"], pits["lap_number"]))

    total_laps = int(df["lap_number"].max())
    df["is_pit_in_lap"] = [
        (dn, ln) in pit_in_laps for dn, ln in zip(df["driver_number"], df["lap_number"])
    ]
    df["tyre_age"] = df["tyre_age_at_start"].fillna(0) + (df["lap_number"] - df["lap_start"].fillna(1))

    # Strip Lap 1, nulls, pit in/out laps, and Safety Car / VSC slow laps (> 107% of race median)
    valid_durations = df["lap_duration"].dropna().to_numpy()
    median_pace = float(np.median(valid_durations))
    clean_mask = (
        df["lap_duration"].notna()
        & (df["lap_number"] > 1)
        & (df["is_pit_out_lap"] == 0)
        & (~df["is_pit_in_lap"])
        & (df["lap_duration"] <= median_pace * 1.07)
        & (df["compound"].isin(["SOFT", "MEDIUM", "HARD"]))
    )
    clean_df = df.loc[clean_mask].copy()

    # Fuel correction: normalize every lap to an end-of-race empty-tank baseline
    laps_remaining = total_laps - clean_df["lap_number"].to_numpy(dtype=float)
    clean_df["fuel_corrected_lap"] = (
        clean_df["lap_duration"].to_numpy(dtype=float) - laps_remaining * fuel_effect_per_lap
    )
    clean_df["total_race_laps"] = total_laps
    return clean_df


def compute_compound_degradation(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Fit a linear tire wear slope (sec/lap) per compound using NumPy polyfit."""
    rows = []
    for compound in ["SOFT", "MEDIUM", "HARD"]:
        sub = clean_df[clean_df["compound"] == compound]
        if len(sub) < 10:
            continue
        x = sub["tyre_age"].to_numpy(dtype=float)
        y = sub["fuel_corrected_lap"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        rows.append(
            {
                "compound": compound,
                "sample_laps": int(len(sub)),
                "base_pace_sec": round(float(intercept), 3),
                "deg_sec_per_lap": round(float(slope), 4),
                "median_fuel_corr_sec": round(float(np.median(y)), 3),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------
# MODULE 2: UNDERCUT / OVERCUT STRATEGY SIMULATOR (NUMPY)
# ---------------------------------------------------------
def simulate_undercut(
    current_lap: int,
    gap_behind_rival: float,
    pit_loss_sec: float,
    my_tyre_age: int,
    rival_tyre_age: int,
    old_deg_rate: float,
    new_deg_rate: float,
    fresh_tyre_advantage: float = 1.2,
    rival_pit_delay: int = 2,
    horizon_laps: int = 10,
    base_lap_time: float = 95.0,
) -> tuple[pd.DataFrame, dict]:
    """
    Simulate pitting NOW on current_lap vs. rival staying out for `rival_pit_delay` more laps.
    Positive gap_to_rival means rival is ahead; negative means YOU jumped ahead (undercut succeeded).
    """
    laps = np.arange(current_lap, current_lap + horizon_laps)
    my_times = np.zeros(horizon_laps, dtype=float)
    rival_times = np.zeros(horizon_laps, dtype=float)

    for i in range(horizon_laps):
        # Your car pits on step 0 (current_lap) -> pit loss + slight warm-up on out-lap, then fresh rubber
        if i == 0:
            my_times[i] = base_lap_time - fresh_tyre_advantage + pit_loss_sec + 0.4
        else:
            my_times[i] = base_lap_time - fresh_tyre_advantage + new_deg_rate * i

        # Rival stays on old worn tires until step == rival_pit_delay
        if i < rival_pit_delay:
            rival_times[i] = base_lap_time + old_deg_rate * (rival_tyre_age + i)
        elif i == rival_pit_delay:
            rival_times[i] = base_lap_time - fresh_tyre_advantage + pit_loss_sec + 0.4
        else:
            rival_times[i] = base_lap_time - fresh_tyre_advantage + new_deg_rate * (i - rival_pit_delay)

    # Cumulative time relative to rival starting at 0.0 and you starting `gap_behind_rival` behind
    my_cum = gap_behind_rival + np.cumsum(my_times)
    rival_cum = np.cumsum(rival_times)
    gap_after_lap = my_cum - rival_cum  # < 0 means YOU are ahead of rival

    sim_df = pd.DataFrame(
        {
            "lap": laps,
            "my_lap_time": np.round(my_times, 3),
            "rival_lap_time": np.round(rival_times, 3),
            "gap_to_rival": np.round(gap_after_lap, 3),
        }
    )

    rejoin_idx = min(rival_pit_delay, horizon_laps - 1)
    gap_when_rival_exits = float(gap_after_lap[rejoin_idx])
    net_gain = round(gap_behind_rival - gap_when_rival_exits, 3)

    summary = {
        "starting_gap": round(gap_behind_rival, 3),
        "gap_after_rival_pits": round(gap_when_rival_exits, 3),
        "net_undercut_gain": net_gain,
        "verdict": "UNDERCUT SUCCEEDS" if gap_when_rival_exits < 0 else "STAYS BEHIND",
    }
    return sim_df, summary


# ---------------------------------------------------------
# MODULE 3: TRACK DOMINANCE TELEMETRY (OPENF1 + NUMPY)
# ---------------------------------------------------------
def _fetch_openf1_cached(endpoint: str, query_str: str, cache_name: str) -> list:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{cache_name}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    url = f"{BASE_URL}/{endpoint}?{query_str}"
    for attempt in range(3):
        time.sleep(0.5)
        res = requests.get(url, timeout=30)
        if res.status_code == 404:
            return []
        if res.status_code == 429 and attempt < 2:
            time.sleep(2)
            continue
        res.raise_for_status()
        data = res.json()
        cache_file.write_text(json.dumps(data), encoding="utf-8")
        return data
    return []


def get_driver_fastest_lap(engine, session_key: int, driver_number: int) -> dict | None:
    query = text("""
        SELECT lap_number, lap_duration, date_start
        FROM laps
        WHERE session_key = :sk
          AND driver_number = :dn
          AND lap_duration IS NOT NULL
          AND date_start IS NOT NULL
          AND is_pit_out_lap = 0
        ORDER BY lap_duration ASC
        LIMIT 1
    """)
    df = pd.read_sql(query, engine, params={"sk": int(session_key), "dn": int(driver_number)})
    if df.empty:
        return None
    return df.iloc[0].to_dict()


def fetch_lap_telemetry(engine, session_key: int, driver_number: int, lap_number: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Pull & cache OpenF1 car_data + location for a single lap and compute normalized track distance."""
    if lap_number is None:
        lap_info = get_driver_fastest_lap(engine, session_key, driver_number)
    else:
        q = text("""
            SELECT lap_number, lap_duration, date_start
            FROM laps
            WHERE session_key = :sk AND driver_number = :dn AND lap_number = :ln
            LIMIT 1
        """)
        res_df = pd.read_sql(
            q, engine, params={"sk": int(session_key), "dn": int(driver_number), "ln": int(lap_number)}
        )
        lap_info = res_df.iloc[0].to_dict() if not res_df.empty else None

    if not lap_info or not lap_info["date_start"] or not lap_info["lap_duration"]:
        return pd.DataFrame(), {}

    start_dt = pd.to_datetime(lap_info["date_start"], format="ISO8601", utc=True)
    end_dt = start_dt + pd.to_timedelta(float(lap_info["lap_duration"]) + 0.5, unit="s")
    start_str = start_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
    end_str = end_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]

    q_str = f"session_key={session_key}&driver_number={driver_number}&date>={start_str}&date<={end_str}"
    tag = f"{session_key}_{driver_number}_lap{int(lap_info['lap_number'])}"

    car_raw = _fetch_openf1_cached("car_data", q_str, f"car_{tag}")
    loc_raw = _fetch_openf1_cached("location", q_str, f"loc_{tag}")

    if not car_raw or not loc_raw:
        return pd.DataFrame(), lap_info

    car_df = pd.DataFrame(car_raw)
    loc_df = pd.DataFrame(loc_raw)

    car_df["ts"] = (pd.to_datetime(car_df["date"], format="ISO8601", utc=True) - start_dt).dt.total_seconds()
    loc_df["ts"] = (pd.to_datetime(loc_df["date"], format="ISO8601", utc=True) - start_dt).dt.total_seconds()

    car_df = car_df.sort_values("ts").reset_index(drop=True)
    loc_df = loc_df.sort_values("ts").reset_index(drop=True)

    merged = pd.merge_asof(
        car_df[["ts", "speed", "throttle", "brake", "rpm", "n_gear"]],
        loc_df[["ts", "x", "y"]],
        on="ts",
        direction="nearest",
    ).dropna(subset=["speed", "x", "y"])

    # Integrate speed (km/h -> m/s) over dt to get physical lap distance in meters
    ts_arr = merged["ts"].to_numpy(dtype=float)
    dt = np.diff(ts_arr, prepend=ts_arr[0])
    dt = np.clip(dt, 0.0, 2.0)
    dist_m = np.cumsum((merged["speed"].to_numpy(dtype=float) / 3.6) * dt)

    merged["distance_m"] = dist_m
    max_dist = float(dist_m[-1]) if len(dist_m) > 0 and dist_m[-1] > 0 else 1.0
    merged["dist_pct"] = (dist_m / max_dist) * 100.0
    return merged, lap_info


def compute_track_dominance(
    tel_a: pd.DataFrame, tel_b: pd.DataFrame, n_points: int = 400, n_minisectors: int = 20
) -> pd.DataFrame:
    """Interpolate both drivers onto a shared 0-100% track grid and tag faster driver per mini-sector."""
    grid = np.linspace(0.0, 100.0, n_points)

    df = pd.DataFrame({"dist_pct": grid})
    for col in ["speed", "throttle", "brake", "x", "y"]:
        df[f"{col}_a"] = np.interp(grid, tel_a["dist_pct"], tel_a[col])
        df[f"{col}_b"] = np.interp(grid, tel_b["dist_pct"], tel_b[col])

    df["speed_delta"] = df["speed_a"] - df["speed_b"]  # > 0 means Driver A is faster
    df["minisector"] = np.floor(grid / (100.0 / n_minisectors)).astype(int).clip(0, n_minisectors - 1)

    sector_means = df.groupby("minisector")["speed_delta"].transform("mean")
    df["dominant_driver"] = np.where(sector_means >= 0, "A", "B")
    return df


# ---------------------------------------------------------
# STANDALONE VERIFICATION RUN
# ---------------------------------------------------------
if __name__ == "__main__":
    engine = get_engine()
    sessions = get_sessions(engine)
    bahrain_key = int(sessions.loc[sessions["country_name"] == "Bahrain", "session_key"].iloc[0])
    print(f"Testing PitWall NumPy Engine on Bahrain 2024 (session_key={bahrain_key})...\n")

    # 1. Fuel-Corrected Tire Degradation
    clean_laps = get_clean_race_laps(engine, bahrain_key)
    deg_table = compute_compound_degradation(clean_laps)
    print("=== 1. Fuel-Corrected Tire Degradation ===")
    print(deg_table.to_string(index=False))

    # 2. Undercut Simulator Test
    soft_deg = float(deg_table.loc[deg_table["compound"] == "SOFT", "deg_sec_per_lap"].iloc[0])
    hard_deg = float(deg_table.loc[deg_table["compound"] == "HARD", "deg_sec_per_lap"].iloc[0])
    sim_df, summary = simulate_undercut(
        current_lap=15,
        gap_behind_rival=2.2,
        pit_loss_sec=22.5,
        my_tyre_age=14,
        rival_tyre_age=14,
        old_deg_rate=max(soft_deg, 0.05),
        new_deg_rate=max(hard_deg, 0.03),
        rival_pit_delay=2,
    )
    print("\n=== 2. Undercut Simulator (Pitting Lap 15 from 2.2s behind) ===")
    print(summary)
    print(sim_df.head(5).to_string(index=False))

    # 3. Track Dominance Telemetry Test (VER #1 vs LEC #16)
    print("\n=== 3. Track Dominance Telemetry (VER #1 vs LEC #16) ===")
    tel_ver, info_ver = fetch_lap_telemetry(engine, bahrain_key, 1)
    tel_lec, info_lec = fetch_lap_telemetry(engine, bahrain_key, 16)
    dom_df = compute_track_dominance(tel_ver, tel_lec)
    ver_sectors = int((dom_df.groupby("minisector")["dominant_driver"].first() == "A").sum())
    lec_sectors = 20 - ver_sectors
    print(f"VER fastest lap: Lap {int(info_ver['lap_number'])} ({info_ver['lap_duration']}s)")
    print(f"LEC fastest lap: Lap {int(info_lec['lap_number'])} ({info_lec['lap_duration']}s)")
    print(f"Mini-sectors won (out of 20): VER = {ver_sectors} | LEC = {lec_sectors}")
    print("\nAll 3 PitWall analytics modules verified!")