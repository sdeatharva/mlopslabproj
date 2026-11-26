import pandas as pd
import numpy as np
from src.catchpred.clean_stuck_sensor import fix_stuck_sensor


def test_fix_stuck_sensor():
    synthetic_data = pd.DataFrame({
        "date": [
            "2026-04-10",  # before window
            "2026-04-20",  # inside window, stuck value -> should become NaN
            "2026-04-25",  # inside window, valid different value -> keep
            "2026-05-15",  # after window, 2.45 -> keep
        ],
        "wave_height_m": [2.45, 2.45, 3.10, 2.45]
    })
    
    cleaned = fix_stuck_sensor(synthetic_data)
    
    # Only index 1 must become NaN
    assert not np.isnan(cleaned.loc[0, "wave_height_m"])
    assert np.isnan(cleaned.loc[1, "wave_height_m"])
    assert cleaned.loc[2, "wave_height_m"] == 3.10
    assert cleaned.loc[3, "wave_height_m"] == 2.45