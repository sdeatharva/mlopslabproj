import pandas as pd
import numpy as np
from src.catchpred.clean import clean_dataset


def test_clean_dataset_integration():
    dirty_data = pd.DataFrame({
        "record_id": ["R1", "R2", "R1"],  # Duplicate
        "date": ["2026-01-10", "2026-04-20", "2026-01-10"],
        "trip_hours": [4.0, 5.5, 4.0],
        "distance_from_shore_km": [28000.0, 15.0, 28000.0],  # R1 is North Jetty in metres
        "crew": [-1, 4, -1],  # Sentinel in R1
        "wave_height_m": [1.5, 2.45, 1.5],  # Stuck sensor in R2
        "water_temp_c": [28.0, 27.5, 28.0],
        "net_length_m": [1200, 1500, 1200],
        "boat": ["cou. ", "MOT.", "cou. "],  # Spelling variants
        "harbour": ["North Jetty", "South Jetty", "North Jetty"],
        "catch_kg": [250.0, 310.0, 250.0]
    })

    cleaned = clean_dataset(dirty_data)

    # 1. Duplicates dropped
    assert len(cleaned) == 2
    # 2. Unit mixup fixed (28000 -> 28)
    assert cleaned.loc[0, "distance_from_shore_km"] == 28.0
    # 3. Sentinel fixed (-1 -> NaN)
    assert np.isnan(cleaned.loc[0, "crew"])
    # 4. Stuck sensor fixed (2.45 -> NaN for R2)
    assert np.isnan(cleaned.loc[1, "wave_height_m"])
    # 5. Boat spellings normalized
    assert cleaned.loc[0, "boat"] == "country_boat"
    assert cleaned.loc[1, "boat"] == "motorised"