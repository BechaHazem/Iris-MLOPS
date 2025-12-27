import mlflow
from mlflow.tracking import MlflowClient

# Initialize MLflow client
client = MlflowClient()

# Search for runs in the default experiment (experiment_id="0")
runs = client.search_runs(experiment_ids=["0"])

# Find the run with the highest accuracy
best_accuracy = 0
best_run_id = None

for run in runs:
    accuracy = run.data.metrics.get("accuracy", 0)
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_run_id = run.info.run_id

if best_run_id is None:
    raise ValueError("No runs found with accuracy metric.")

print(f"Best run ID: {best_run_id} with accuracy: {best_accuracy}")

# Register the best model
model_uri = f"runs:/{best_run_id}/model"
model_name = "IrisClassifier"

model_version = mlflow.register_model(model_uri, model_name)

print(f"Model registered with version: {model_version.version}")

# Transition the model to Production stage
client.transition_model_version_stage(
    name=model_name,
    version=model_version.version,
    stage="Production"
)

print(f"Model transitioned to Production stage.")