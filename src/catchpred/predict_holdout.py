from pathlib import Path
import yaml
import joblib
import pandas as pd


def generate_holdout_predictions():
    # 1. Load feature columns from params.yaml
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    features = data_cfg["numeric_features"] + data_cfg["categorical_features"]
    holdout_path = Path(data_cfg["holdout_path"])

    # 2. Load holdout features
    holdout_df = pd.read_csv(holdout_path)
    print(f"Loaded holdout features: {len(holdout_df)} rows")

    # 3. Load champion model
    model = joblib.load("models/model.joblib")

    # 4. Predict
    predictions = model.predict(holdout_df[features])

    # 5. Format output
    output_df = pd.DataFrame({
        "record_id": holdout_df["record_id"],
        "prediction": predictions
    })

    # Save to predictions/holdout_predictions.csv
    pred_dir = Path("predictions")
    pred_dir.mkdir(parents=True, exist_ok=True)
    output_path = pred_dir / "holdout_predictions.csv"

    output_df.to_csv(output_path, index=False)
    print(f"Saved {len(output_df)} predictions to {output_path}")


if __name__ == "__main__":
    generate_holdout_predictions()