import pandas as pd
import numpy as np
from src.catchpred.clean_units_sentinels import fix_units_and_sentinels


def test_fix_units_and_sentinels():
    synthetic_data = pd.DataFrame({
        "harbour": ["North Jetty", "South Jetty", "North Jetty"],
        "distance_from_shore_km": [30000.0, 30.0, 25000.0],
        "crew": [4, -1, 6]
    })
    
    cleaned = fix_units_and_sentinels(synthetic_data)
    
    # North Jetty distances must be scaled by 1/1000
    assert cleaned.loc[0, "distance_from_shore_km"] == 30.0
    assert cleaned.loc[1, "distance_from_shore_km"] == 30.0
    assert cleaned.loc[2, "distance_from_shore_km"] == 25.0
    
    # Crew == -1 must become NaN
    assert cleaned.loc[0, "crew"] == 4
    assert np.isnan(cleaned.loc[1, "crew"])
    assert cleaned.loc[2, "crew"] == 6