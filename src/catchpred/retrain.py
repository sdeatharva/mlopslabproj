import hashlib
from pathlib import Path
import yaml
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.base import clone
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.catchpred.clean import clean_dataset
from src.catchpred.monitoring import run_monitoring_audit


def get_file_sha256(filepath: str) -> str:
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha256.update(chunk)
    return sha256.hexdigest()


def run_stage4():
    # 1. Load configuration
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    mlflow_cfg = params["mlflow"]
    numeric_cols = data_cfg["numeric_features"]
    features = numeric_cols + data_cfg["categorical_features"]
    target = data_cfg["target"]

    # Safety guard: this script must run exactly once, on a registry that holds only v1
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    existing_versions = MlflowClient().search_model_versions(f"name='{mlflow_cfg['model_name']}'")
    if len(existing_versions) != 1:
        raise SystemExit(
            f"Registry has {len(existing_versions)} versions, expected exactly 1. "
            "Restore mlflow.db, models/model.joblib and reports/findings.yaml from commit 8658a00 first."
        )

    # 2. Clean train and later datasets
    raw_train = pd.read_csv(data_cfg["raw_train_path"])
    raw_later = pd.read_csv(data_cfg["raw_later_path"])
    clean_train = clean_dataset(raw_train, params=params)
    clean_later = clean_dataset(raw_later, params=params)

    # 3. Load the REGISTERED v1 (the current champion file, before retraining)
    v1_model = joblib.load("models/model.joblib")

    # 4. Run Part A Monitoring
    psi_scores, most_drifted, mae_groups, worst_group = run_monitoring_audit(
        clean_train, clean_later, v1_model, numeric_cols, features
    )
    print("\n--- Part A: Monitoring Results ---")
    print(f"PSI Scores: {psi_scores}")
    print(f"Most Drifted Feature: {most_drifted}")
    print(f"MAE by Harbour: {mae_groups}")
    print(f"Worst Served Group: {worst_group}")

    # 5. Split later.csv by time (70% train / 30% check)
    clean_later_sorted = clean_later.sort_values(by="date", kind="stable").reset_index(drop=True)
    split_idx = int(len(clean_later_sorted) * 0.7)
    later_train = clean_later_sorted.iloc[:split_idx]
    later_check = clean_later_sorted.iloc[split_idx:]

    X_check = later_check[features]
    y_check = later_check[target]

    # Evaluate v1 on check set
    preds_v1 = v1_model.predict(X_check)
    mae_v1 = round(float(mean_absolute_error(y_check, preds_v1)), 4)

    # 6. Train v2 on clean train + first 70% of later
    combined_train = pd.concat([clean_train, later_train], ignore_index=True)
    X_train_v2 = combined_train[features]
    y_train_v2 = combined_train[target]

    v2_model = clone(v1_model)
    v2_model.fit(X_train_v2, y_train_v2)

    # Evaluate v2 on check set
    preds_v2 = v2_model.predict(X_check)
    mae_v2 = round(float(mean_absolute_error(y_check, preds_v2)), 4)

    # 7. Apply promotion rule: v2 must be at least 5% lower than v1 (v2 <= 0.95 * v1)
    threshold = round(0.95 * mae_v1, 4)
    promote = mae_v2 <= threshold
    decision = "promote" if promote else "keep"

    print("\n--- Part B: Retrain & Promotion Evaluation ---")
    print(f"mae_v1_on_check: {mae_v1:.4f} kg")
    print(f"mae_v2_on_check: {mae_v2:.4f} kg")
    print(f"5% Improvement Threshold: {threshold:.4f} kg")
    print(f"Decision: {decision}")

    # 8. Log v2 to MLflow SQLite
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])
    model_name = mlflow_cfg["model_name"]
    data_sha = get_file_sha256(data_cfg["raw_train_path"])

    with mlflow.start_run(run_name="v2_retrained_model"):
        mlflow.log_param("data_sha256", data_sha)
        mlflow.log_param("training_rows", len(combined_train))
        mlflow.log_metric("mae_v1_check", mae_v1)
        mlflow.log_metric("mae_v2_check", mae_v2)
        mlflow.log_metric("val_mae", mae_v2)

        mlflow.sklearn.log_model(
            sk_model=v2_model,
            artifact_path="model",
            serialization_format="cloudpickle"
        )
        run_id = mlflow.active_run().info.run_id

    # Register as version 2
    reg_v2 = mlflow.register_model(model_uri=f"runs:/{run_id}/model", name=model_name)
    v2_version = int(reg_v2.version)
    print(f"Registered {model_name} version {v2_version}")

    client = MlflowClient()
    champion_version = 1

    if promote:
        client.set_registered_model_alias(model_name, "champion", v2_version)
        joblib.dump(v2_model, "models/model.joblib")
        champion_version = v2_version
        print(f"Promoted version {v2_version} to '@champion' and updated models/model.joblib")
    else:
        print("Model v1 retained as '@champion'")

    # 9. Update reports/findings.yaml
    findings_path = Path("reports/findings.yaml")
    with open(findings_path, "r") as f:
        findings = yaml.safe_load(f)

    findings.setdefault("tracking", {})
    findings["tracking"]["champion_version"] = champion_version

    findings.setdefault("monitoring", {})
    findings["monitoring"]["psi"] = psi_scores
    findings["monitoring"]["most_drifted_feature"] = most_drifted
    findings["monitoring"]["mae_by_group"] = mae_groups
    findings["monitoring"]["worst_served_group"] = worst_group
    findings["monitoring"]["mae_v1_on_check"] = mae_v1
    findings["monitoring"]["mae_v2_on_check"] = mae_v2
    findings["monitoring"]["decision"] = decision

    with open(findings_path, "w") as f:
        yaml.safe_dump(findings, f, sort_keys=False)
    print("Updated reports/findings.yaml with Stage 4 monitoring results.")


if __name__ == "__main__":
    run_stage4()