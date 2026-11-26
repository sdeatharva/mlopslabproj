import pandas as pd
import numpy as np


def fix_units_and_sentinels(
    df: pd.DataFrame,
    dist_col: str = "distance_from_shore_km",
    harbour_col: str = "harbour",
    affected_harbour: str = "North Jetty",
    factor: float = 1000.0,
    crew_col: str = "crew",
    sentinel_val: int = -1
) -> pd.DataFrame:
    """
    1. North Jetty recorded distance in metres instead of km; divide by 1000.
    2. Crew recorded sentinel -1 instead of blank; treat as np.nan.
    """
    df = df.copy()

    # Unit mixup correction
    if dist_col in df.columns and harbour_col in df.columns:
        mask_harbour = df[harbour_col] == affected_harbour
        df.loc[mask_harbour, dist_col] = df.loc[mask_harbour, dist_col] / factor

    # Sentinel value correction
    if crew_col in df.columns:
        mask_sentinel = df[crew_col] == sentinel_val
        df.loc[mask_sentinel, crew_col] = np.nan

    return df