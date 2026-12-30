CREATE TABLE IF NOT EXISTS sessions (
    session_key INT PRIMARY KEY,
    meeting_key INT,
    year INT,
    country_name VARCHAR(100),
    circuit_short_name VARCHAR(100),
    session_name VARCHAR(100),
    date_start VARCHAR(50)
);

CREATE TABLE IF NOT EXISTS drivers (
    session_key INT NOT NULL,
    driver_number INT NOT NULL,
    name_acronym VARCHAR(10),
    full_name VARCHAR(100),
    team_name VARCHAR(100),
    team_colour VARCHAR(20),
    PRIMARY KEY (session_key, driver_number)
);

CREATE TABLE IF NOT EXISTS laps (
    session_key INT NOT NULL,
    driver_number INT NOT NULL,
    lap_number INT NOT NULL,
    lap_duration DOUBLE,
    duration_sector_1 DOUBLE,
    duration_sector_2 DOUBLE,
    duration_sector_3 DOUBLE,
    i1_speed DOUBLE,
    i2_speed DOUBLE,
    st_speed DOUBLE,
    is_pit_out_lap TINYINT(1),
    date_start VARCHAR(50),
    PRIMARY KEY (session_key, driver_number, lap_number)
);

CREATE TABLE IF NOT EXISTS stints (
    session_key INT NOT NULL,
    driver_number INT NOT NULL,
    stint_number INT NOT NULL,
    compound VARCHAR(20),
    lap_start INT,
    lap_end INT,
    tyre_age_at_start INT,
    PRIMARY KEY (session_key, driver_number, stint_number)
);

CREATE TABLE IF NOT EXISTS pit_stops (
    id INT AUTO_INCREMENT PRIMARY KEY,
    session_key INT NOT NULL,
    driver_number INT NOT NULL,
    lap_number INT NOT NULL,
    pit_duration DOUBLE,
    lane_duration DOUBLE,
    stop_duration DOUBLE,
    date VARCHAR(50),
    INDEX idx_pit_session_driver (session_key, driver_number, lap_number)
);