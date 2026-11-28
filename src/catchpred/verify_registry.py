import mlflow
from mlflow.tracking import MlflowClient


def verify():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()
    model_name = "mp056-fishing-catch-model"

    model = client.get_registered_model(model_name)
    versions = client.search_model_versions(f"name='{model_name}'")

    print(f"Model Name: {model_name}")
    print(f"Total Versions: {len(versions)}")
    for v in versions:
        print(f" - Version {v.version}: Run ID {v.run_id}, Status: {v.status}")
    print(f"Aliases: {model.aliases}")

    assert len(versions) >= 2, "Handbook requires 2 or more registered versions"
    assert "champion" in model.aliases, "Champion alias must be assigned"
    print("\nMLflow audit passed cleanly!")


if __name__ == "__main__":
    verify()