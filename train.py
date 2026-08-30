import subprocess
import numpy as np
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score

SEED = 42
MODEL_NAME = "mnist-mlp"

mlflow.set_tracking_uri("sqlite:///mlflow.db")
experiment_name = "q4-mnist-mlp"
if mlflow.get_experiment_by_name(experiment_name) is None:
    mlflow.create_experiment(experiment_name, artifact_location="mlartifacts")
mlflow.set_experiment(experiment_name)

data = np.load("data/mnist_subset.npz")
X = data["X"] / 255.0
y = data["y"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()

with mlflow.start_run(run_name="partnerA-mlp") as run:
    hidden_layer_sizes = (128,)
    learning_rate_init = 0.01
    alpha = 0.0001
    max_iter = 20

    mlflow.log_param("hidden_layer_sizes", hidden_layer_sizes)
    mlflow.log_param("learning_rate_init", learning_rate_init)
    mlflow.log_param("alpha", alpha)
    mlflow.log_param("max_iter", max_iter)
    mlflow.log_param("seed", SEED)
    mlflow.set_tag("git_commit", git_commit)

    model = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        learning_rate_init=learning_rate_init,
        alpha=alpha,
        max_iter=max_iter,
        random_state=SEED,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_macro", f1)

    mlflow.sklearn.log_model(model, name="model")
    run_id = run.info.run_id
    print(f"accuracy={acc:.4f}  f1_macro={f1:.4f}  seed={SEED}  git_commit={git_commit[:8]}")

client = MlflowClient()
mv = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
client.transition_model_version_stage(name=MODEL_NAME, version=mv.version, stage="Staging")
print(f"registered {MODEL_NAME} v{mv.version} -> Staging")
