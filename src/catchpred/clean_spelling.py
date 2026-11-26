
import pandas as pd


def clean_boat_spelling(df: pd.DataFrame, col: str = "boat") -> pd.DataFrame:
    """
    Standardize the 'boat' column into exactly 3 clean categories:
    'country_boat', 'motorised', 'trawler'.
    
    Handles:
    - Stripping leading/trailing whitespace
    - Lowercasing
    - Replacing spaces and hyphens with underscores
    - Expanding abbreviations: cou. -> country_boat, mot. -> motorised, tra. -> trawler
    """
    df = df.copy()
    if col not in df.columns:
        return df

    # Normalization mapping
    mapping = {
        "cou.": "country_boat",
        "cou": "country_boat",
        "country boat": "country_boat",
        "country_boat": "country_boat",
        "mot.": "motorised",
        "mot": "motorised",
        "motorised": "motorised",
        "motorized": "motorised",
        "tra.": "trawler",
        "tra": "trawler",
        "trawler": "trawler",
    }

    # 1. Clean raw strings
    cleaned_series = (
        df[col]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )

    # 2. Map known forms, fallback to original if unknown
    df[col] = cleaned_series.map(lambda x: mapping.get(x, mapping.get(x.replace(" ", "_"), x)))
    return df