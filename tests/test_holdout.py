from pathlib import Path
import pandas as pd


def test_holdout_predictions_format():
    pred_path = Path("predictions/holdout_predictions.csv")
    if not pred_path.exists():
        return  # Skipped until prediction script is executed

    df = pd.read_csv(pred_path)
    assert list(df.columns) == ["record_id", "prediction"]
    assert len(df) == 250
    assert not df["record_id"].isnull().any()
    assert not df["prediction"].isnull().any()