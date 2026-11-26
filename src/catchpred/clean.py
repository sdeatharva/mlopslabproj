"""
Master data cleaning orchestrator.
Calls everyone's fixes in strict, logical order.
"""
from pathlib import Path
from typing import Optional, Dict, Any
import yaml
import pandas as pd

from src.catchpred.clean_duplicates import remove_duplicates
from src.catchpred.clean_units_sentinels import fix_units_and_sentinels
from src.catchpred.clean_stuck_sensor import fix_stuck_sensor
from src.catchpred.clean_spelling import clean_boat_spelling


def clean_dataset(df: pd.DataFrame, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """
    Executes the complete data cleaning pipeline:
    1. Removes duplicate records (Yash)
    2. Corrects North Jetty distance unit mixup & crew sentinel -1 (Prashant)
    3. Masks stuck wave height sensor values to NaN (Vedant)
    4. Normalizes boat spelling variants to 3 clean levels (Harshit)
    """
    if params is None:
        params_file = Path("params.yaml")
        if params_file.exists():
            with open(params_file, "r") as f:
                params = yaml.safe_load(f)
        else:
            params = {}

    cleaning_cfg = params.get("cleaning", {})
    unit_cfg = cleaning_cfg.get("unit_mixup", {})
    sentinel_cfg = cleaning_cfg.get("sentinel", {})
    stuck_cfg = cleaning_cfg.get("stuck_sensor", {})

    # Step 1: Remove duplicates
    cleaned_df = remove_duplicates(df)

    # Step 2: Correct unit mixups and sentinels
    cleaned_df = fix_units_and_sentinels(
        cleaned_df,
        affected_harbour=unit_cfg.get("affected_harbour", "North Jetty"),
        factor=unit_cfg.get("factor", 1000.0),
        sentinel_val=sentinel_cfg.get("crew_value", -1)
    )

    # Step 3: Handle stuck sensor
    cleaned_df = fix_stuck_sensor(
        cleaned_df,
        col=stuck_cfg.get("column", "wave_height_m"),
        stuck_val=stuck_cfg.get("stuck_value", 2.45),
        start_date=stuck_cfg.get("start_date", "2026-04-19"),
        end_date=stuck_cfg.get("end_date", "2026-05-09")
    )

    # Step 4: Normalize spelling variants
    cleaned_df = clean_boat_spelling(cleaned_df)

    return cleaned_df