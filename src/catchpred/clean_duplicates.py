import pandas as pd


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove all duplicate rows across all columns, keeping the first occurrence.
    """
    return df.drop_duplicates().copy().reset_index(drop=True)