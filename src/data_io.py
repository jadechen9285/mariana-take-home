from dataclasses import dataclass
from pathlib import Path
import pandas as pd

from config import DATA_DIR


@dataclass(frozen=True)
class MineDataset:
    weather: pd.DataFrame
    cycles: pd.DataFrame
    legs: pd.DataFrame
    downtime: pd.DataFrame


def load_mine_data(data_dir: Path = DATA_DIR) -> MineDataset:
    weather = (
        pd.read_csv(data_dir / "weather_hourly.csv", parse_dates=["hour_start"])
        .sort_values("hour_start")
        .reset_index(drop=True)
    )
    cycles = pd.read_csv(data_dir / "haul_cycles.csv", parse_dates=["cycle_end"])
    legs = pd.read_csv(data_dir / "haul_legs.csv", parse_dates=["leg_start"])
    downtime = pd.read_csv(data_dir / "truck_downtime.csv", parse_dates=["start", "end"])
    return MineDataset(weather=weather, cycles=cycles, legs=legs, downtime=downtime)