import requests
import pandas as pd

# 1. Get the session_key for the 2024 Bahrain Grand Prix Race
res = requests.get(
    "https://api.openf1.org/v1/sessions",
    params={"year": 2024, "country_name": "Bahrain", "session_name": "Race"},
    timeout=30,
)
res.raise_for_status()
session = res.json()[0]
session_key = session["session_key"]
print(f"Loaded: {session['country_name']} {session['year']} {session['session_name']} (key: {session_key})")

# 2. Pull laps and tire stints
laps = pd.DataFrame(
    requests.get("https://api.openf1.org/v1/laps", params={"session_key": session_key}, timeout=30).json()
)
stints = pd.DataFrame(
    requests.get("https://api.openf1.org/v1/stints", params={"session_key": session_key}, timeout=30).json()
)

print(f"Total laps: {len(laps)} | Total stints: {len(stints)}")
print("\nSample Laps:")
print(laps[["driver_number", "lap_number", "lap_duration", "duration_sector_1", "duration_sector_2"]].head())
print("\nSample Stints:")
print(stints[["driver_number", "stint_number", "compound", "lap_start", "lap_end", "tyre_age_at_start"]].head())