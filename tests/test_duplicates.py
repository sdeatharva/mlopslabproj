import pandas as pd
from src.catchpred.clean_duplicates import remove_duplicates


def test_remove_duplicates():
    data_with_duplicates = pd.DataFrame({
        "record_id": ["REC_001", "REC_002", "REC_001"],
        "trip_hours": [4.5, 6.0, 4.5],
        "catch_kg": [120.0, 310.0, 120.0]
    })
    
    cleaned = remove_duplicates(data_with_duplicates)
    
    # 3 rows with 1 exact duplicate must result in 2 unique rows
    assert len(cleaned) == 2
    assert cleaned.duplicated().sum() == 0
    assert list(cleaned["record_id"]) == ["REC_001", "REC_002"]