"""Central configuration: paths, pitch geometry and which competitions to use."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# StatsBomb pitch is 120 x 80 yards, goal centred on x = 120.
PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
GOAL_X = 120.0
GOAL_Y = 40.0
GOAL_WIDTH = 8.0
POST_LEFT = (GOAL_X, GOAL_Y - GOAL_WIDTH / 2)   # (120, 36)
POST_RIGHT = (GOAL_X, GOAL_Y + GOAL_WIDTH / 2)  # (120, 44)

# (competition_id, season_id, label) available in StatsBomb open data.
COMPETITIONS = [
    (2, 27, "Premier League 2015/16"),
    (9, 281, "Bundesliga 2023/24"),
    (43, 3, "World Cup 2018"),
    (43, 106, "World Cup 2022"),
    (55, 43, "Euro 2020"),
    (55, 282, "Euro 2024"),
]

RANDOM_STATE = 42
N_SPLITS = 5
