import hashlib
from pathlib import Path
import yaml
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.catchpred.clean import clean_dataset
from src.catchpred.pipeline import build_model_pipeline


def compute_file_sha256(filepath: str) -> str:
    """Compute exact SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha256.update(chunk)
    return sha256.hexdigest()


def update_findings_tracking(experiment_name: str, best_run_id: str, model_name: str, version: int):
    """Updates the tracking section of reports/findings.yaml."""
    findings_path = Path("reports/findings.yaml")
    if not findings_path.exists():
        return
        
    with open(findings_path, "r") as f:
        findings = yaml.safe_load(f)

    findings.setdefault("tracking", {})
    findings["tracking"]["experiment_name"] = experiment_name
    findings["tracking"]["best_run_id"] = best_run_id
    findings["tracking"]["registered_model_name"] = model_name
    findings["tracking"]["champion_version"] = int(version)

    with open(findings_path, "w") as f:
        yaml.safe_dump(findings, f, sort_keys=False)
    print(f"Updated {findings_path} with champion details.")


def train_models():
    # 1. Load parameters
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    mlflow_cfg = params["mlflow"]
    model_cfg = params["model"]

    # 2. Compute data hash of raw train.csv (Handbook requirement)
    train_path = data_cfg["raw_train_path"]
    data_sha256 = compute_file_sha256(train_path)
    print(f"Original train.csv SHA256: {data_sha256}")

    # 3. Clean training data
    raw_df = pd.read_csv(train_path)
    clean_df = clean_dataset(raw_df, params=params)

    features = data_cfg["numeric_features"] + data_cfg["categorical_features"]
    target = data_cfg["target"]

    X = clean_df[features]
    y = clean_df[target]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=model_cfg.get("test_size", 0.2),
        random_state=model_cfg.get("random_state", 42)
    )

    # 4. Set up MLflow SQLite tracking
    tracking_uri = mlflow_cfg["tracking_uri"]
    experiment_name = mlflow_cfg["experiment_name"]
    model_name = mlflow_cfg["model_name"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    # Define 3 candidate model pipelines
    candidates = [
        {
            "name": "Ridge_Baseline",
            "regressor": Ridge(alpha=10.0),
            "params": {"model_type": "Ridge", "alpha": 10.0}
        },
        {
            "name": "Random_Forest",
            "regressor": RandomForestRegressor(
                n_estimators=model_cfg.get("n_estimators", 100),
                max_depth=model_cfg.get("max_depth", 8),
                random_state=model_cfg.get("random_state", 42)
            ),
            "params": {
                "model_type": "RandomForestRegressor",
                "n_estimators": model_cfg.get("n_estimators", 100),
                "max_depth": model_cfg.get("max_depth", 8)
            }
        },
        {
            "name": "Gradient_Boosting",
            "regressor": GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.08,
                max_depth=4,
                random_state=model_cfg.get("random_state", 42)
            ),
            "params": {
                "model_type": "GradientBoostingRegressor",
                "n_estimators": 100,
                "learning_rate": 0.08,
                "max_depth": 4
            }
        }
    ]

    best_mae = float("inf")
    best_run_id = None
    best_pipeline = None

    print(f"\n--- Running 3 MLflow Candidate Experiments ---")
    for cand in candidates:
        pipeline = build_model_pipeline(
            cand["regressor"],
            data_cfg["numeric_features"],
            data_cfg["categorical_features"]
        )

        with mlflow.start_run(run_name=cand["name"]) as run:
            # Mandatory handbook parameter
            mlflow.log_param("data_sha256", data_sha256)
            for p_name, p_val in cand["params"].items():
                mlflow.log_param(p_name, p_val)

            pipeline.fit(X_train, y_train)
            val_preds = pipeline.predict(X_val)

            # Metric name MUST contain 'mae'
            val_mae = float(mean_absolute_error(y_val, val_preds))
            mlflow.log_metric("val_mae", val_mae)
            print(f"Run '{cand['name']}' -> val_mae: {val_mae:.3f} kg")

            # Log model with cloudpickle
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                serialization_format="cloudpickle"
            )

            if val_mae < best_mae:
                best_mae = val_mae
                best_run_id = run.info.run_id
                best_pipeline = pipeline

    print(f"\nBest Model Run ID: {best_run_id} with MAE: {best_mae:.3f} kg")

    # 5. Register best model & assign champion alias
    model_uri = f"runs:/{best_run_id}/model"
    reg_model = mlflow.register_model(model_uri=model_uri, name=model_name)
    
    client = MlflowClient()
    client.set_registered_model_alias(
        name=model_name,
        alias="champion",
        version=reg_model.version
    )
    print(f"Assigned alias '@champion' to {model_name} version {reg_model.version}")

    # 6. Save model to models/model.joblib for FastAPI service
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = models_dir / "model.joblib"
    joblib.dump(best_pipeline, model_save_path)
    print(f"Saved champion pipeline to {model_save_path}")

    # 7. Update reports/findings.yaml
    update_findings_tracking(
        experiment_name=experiment_name,
        best_run_id=best_run_id,
        model_name=model_name,
        version=int(reg_model.version)
    )


if __name__ == "__main__":
    train_models()
"""
Training script with MLflow tracking, candidate evaluations, and champion registry.
Owner: Neev Rajhans Kumar
"""
import hashlib
from pathlib import Path
import yaml
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.catchpred.clean import clean_dataset
from src.catchpred.pipeline import build_model_pipeline


def compute_file_sha256(filepath: str) -> str:
    """Compute exact SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha256.update(chunk)
    return sha256.hexdigest()


def update_findings_tracking(experiment_name: str, best_run_id: str, model_name: str, version: int):
    """Updates the tracking section of reports/findings.yaml."""
    findings_path = Path("reports/findings.yaml")
    if not findings_path.exists():
        return
        
    with open(findings_path, "r") as f:
        findings = yaml.safe_load(f)

    findings.setdefault("tracking", {})
    findings["tracking"]["experiment_name"] = experiment_name
    findings["tracking"]["best_run_id"] = best_run_id
    findings["tracking"]["registered_model_name"] = model_name
    findings["tracking"]["champion_version"] = int(version)

    with open(findings_path, "w") as f:
        yaml.safe_dump(findings, f, sort_keys=False)
    print(f"Updated {findings_path} with champion details.")


def train_models():
    # 1. Load parameters
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    data_cfg = params["data"]
    mlflow_cfg = params["mlflow"]
    model_cfg = params["model"]

    # 2. Compute data hash of raw train.csv (Handbook requirement)
    train_path = data_cfg["raw_train_path"]
    data_sha256 = compute_file_sha256(train_path)
    print(f"Original train.csv SHA256: {data_sha256}")

    # 3. Clean training data
    raw_df = pd.read_csv(train_path)
    clean_df = clean_dataset(raw_df, params=params)

    features = data_cfg["numeric_features"] + data_cfg["categorical_features"]
    target = data_cfg["target"]

    X = clean_df[features]
    y = clean_df[target]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=model_cfg.get("test_size", 0.2),
        random_state=model_cfg.get("random_state", 42)
    )

    # 4. Set up MLflow SQLite tracking
    tracking_uri = mlflow_cfg["tracking_uri"]
    experiment_name = mlflow_cfg["experiment_name"]
    model_name = mlflow_cfg["model_name"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    # Define 3 candidate model pipelines
    candidates = [
        {
            "name": "Ridge_Baseline",
            "regressor": Ridge(alpha=10.0),
            "params": {"model_type": "Ridge", "alpha": 10.0}
        },
        {
            "name": "Random_Forest",
            "regressor": RandomForestRegressor(
                n_estimators=model_cfg.get("n_estimators", 100),
                max_depth=model_cfg.get("max_depth", 8),
                random_state=model_cfg.get("random_state", 42)
            ),
            "params": {
                "model_type": "RandomForestRegressor",
                "n_estimators": model_cfg.get("n_estimators", 100),
                "max_depth": model_cfg.get("max_depth", 8)
            }
        },
        {
            "name": "Gradient_Boosting",
            "regressor": GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.08,
                max_depth=4,
                random_state=model_cfg.get("random_state", 42)
            ),
            "params": {
                "model_type": "GradientBoostingRegressor",
                "n_estimators": 100,
                "learning_rate": 0.08,
                "max_depth": 4
            }
        }
    ]

    best_mae = float("inf")
    best_run_id = None
    best_pipeline = None

    print(f"\n--- Running 3 MLflow Candidate Experiments ---")
    for cand in candidates:
        pipeline = build_model_pipeline(
            cand["regressor"],
            data_cfg["numeric_features"],
            data_cfg["categorical_features"]
        )

        with mlflow.start_run(run_name=cand["name"]) as run:
            # Mandatory handbook parameter
            mlflow.log_param("data_sha256", data_sha256)
            for p_name, p_val in cand["params"].items():
                mlflow.log_param(p_name, p_val)

            pipeline.fit(X_train, y_train)
            val_preds = pipeline.predict(X_val)

            # Metric name MUST contain 'mae'
            val_mae = float(mean_absolute_error(y_val, val_preds))
            mlflow.log_metric("val_mae", val_mae)
            print(f"Run '{cand['name']}' -> val_mae: {val_mae:.3f} kg")

            # Log model with cloudpickle
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                serialization_format="cloudpickle"
            )

            if val_mae < best_mae:
                best_mae = val_mae
                best_run_id = run.info.run_id
                best_pipeline = pipeline

    print(f"\nBest Model Run ID: {best_run_id} with MAE: {best_mae:.3f} kg")

    # 5. Register best model & assign champion alias
    model_uri = f"runs:/{best_run_id}/model"
    reg_model = mlflow.register_model(model_uri=model_uri, name=model_name)
    
    client = MlflowClient()
    client.set_registered_model_alias(
        name=model_name,
        alias="champion",
        version=reg_model.version
    )
    print(f"Assigned alias '@champion' to {model_name} version {reg_model.version}")

    # 6. Save model to models/model.joblib for FastAPI service
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = models_dir / "model.joblib"
    joblib.dump(best_pipeline, model_save_path)
    print(f"Saved champion pipeline to {model_save_path}")

    # 7. Update reports/findings.yaml
    update_findings_tracking(
        experiment_name=experiment_name,
        best_run_id=best_run_id,
        model_name=model_name,
        version=int(reg_model.version)
    )


if __name__ == "__main__":
    train_models()