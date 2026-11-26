
import pandas as pd
from src.catchpred.clean_spelling import clean_boat_spelling


def test_clean_boat_spelling():
    dirty_data = pd.DataFrame({
        "boat": [
            "cou. ",
            "MOT.",
            "trawler",
            " tra",
            "Country_Boat",
            "  motorised  ",
            "country boat",
            "TRAWLER"
        ]
    })
    
    cleaned = clean_boat_spelling(dirty_data)
    valid_levels = {"country_boat", "motorised", "trawler"}
    
    # Verify all output rows are normalized into the exact 3 allowed levels
    assert set(cleaned["boat"].unique()).issubset(valid_levels)
    assert len(cleaned) == len(dirty_data)
    assert cleaned["boat"].iloc[0] == "country_boat"
    assert cleaned["boat"].iloc[1] == "motorised"
    assert cleaned["boat"].iloc[3] == "trawler"