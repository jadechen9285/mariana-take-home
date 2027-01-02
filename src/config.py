from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FIG_DIR = PROJECT_ROOT / "figures"

DAY_SHIFT_START = 7
DAY_SHIFT_END = 16  # 07:00–16:59
DOWNTIME_CUTOFF = pd.Timestamp("2025-10-22 10:00:00")
BASELINE_MIN_S = 1.0
BASELINE_MAX_S = 600.0
FLEET_MINUTES_PER_HOUR = 120.0

WEATHER_STATE_ORDER = [
    "0_Strictly_Dry",
    "1_Post_Rain_12_24h",
    "2_Post_Rain_0_12h",
    "3_Light_Rain_<1mm",
    "4_Rain_>=1mm",
]