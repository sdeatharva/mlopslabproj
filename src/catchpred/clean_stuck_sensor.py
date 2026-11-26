import pandas as pd
import numpy as np


def fix_stuck_sensor(
    df: pd.DataFrame,
    col: str = "wave_height_m",
    stuck_val: float = 2.45,
    start_date: str = "2026-04-19",
    end_date: str = "2026-05-09"
) -> pd.DataFrame:
    """
    Identifies the frozen sensor reading (2.45m) between 2026-04-19 and 2026-05-09
    and treats them as missing (np.nan) so the pipeline imputer can handle them.
    """
    df = df.copy()
    if col not in df.columns or "date" not in df.columns:
        return df

    # Mask records that fall within the stuck sensor anomaly window with the stuck value
    stuck_mask = (
        (df["date"] >= start_date) &
        (df["date"] <= end_date) &
        (np.isclose(df[col], stuck_val, atol=1e-5))
    )
    df.loc[stuck_mask, col] = np.nan
    return df