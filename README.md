# PitWall — Formula 1 Telemetry & Pit-Strategy Simulator

An end-to-end Formula 1 race engineering and analytics platform built with **Python, NumPy, MySQL, Streamlit, and Plotly**. PitWall ingests timing and car telemetry (~3.7 Hz) via the OpenF1 API, stores normalized race data in a MySQL warehouse, and models live race strategy decisions interactively.

## Core Modules

1. **Track Dominance (Telemetry & Mini-Sectors):** Aligns two drivers' fastest laps onto a shared 400-point distance grid using `np.interp`, overlays speed, throttle, and brake traces, and colors a 20-minisector circuit map by dominant driver.
2. **Fuel-Corrected Tire Degradation:** Strips Lap 1, pit in/out laps, and Safety Car/VSC outliers, normalizes lap times for fuel burn (~0.06 s/lap), and fits linear degradation slopes per compound (`SOFT`, `MEDIUM`, `HARD`) via `np.polyfit`.
3. **Undercut / Overcut Simulator:** Models lap-by-lap race gaps with NumPy arrays to test whether pitting early overcomes pit-lane loss and nets track position when a rival boxes later.

## Dashboard Preview

### Track Dominance
![Track Dominance](assets/track_dominance.jpeg)

### Fuel-Corrected Tire Degradation
![Tire Degradation](assets/tire_degradation.jpeg)

### Undercut / Overcut Simulator
![Undercut Simulator](assets/undercut_simulator.jpeg)

## Tech Stack
* **ETL & Ingestion:** Python, `requests`, Pandas, OpenF1 API
* **Data Warehouse:** MySQL (`sessions`, `drivers`, `laps`, `stints`, `pit_stops`), SQLAlchemy, PyMySQL
* **Analytics Engine:** NumPy (`np.interp`, `np.polyfit`, vectorized cumulative strategy simulation)
* **Frontend & Visualization:** Streamlit, Plotly

## Setup & Run Locally

1. **Clone the repository and create a virtual environment:**
   ```bash
   git clone [https://github.com/rohitmalik-svg/pitwall-f1.git](https://github.com/rohitmalik-svg/pitwall-f1.git)
   cd pitwall-f1
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure MySQL:**
   Create an empty database named `pitwall_f1`, copy `.env.example` to `.env`, and add your local MySQL credentials.

3. **Load race data into MySQL (2024 Bahrain & Silverstone):**
   ```bash
   python scripts/01_load_f1_to_mysql.py
   ```

4. **Launch the dashboard:**
   ```bash
   streamlit run app.py
   ```