# MNIST MLP — Reproducible MLflow Runs

A self-contained MLflow experiment that trains an `MLPClassifier` on a 6,000-sample
subset of MNIST and logs six runs (sweeping `hidden_layer_sizes` × `learning_rate_init`).
The dataset is fetched automatically via `fetch_openml`, so no data files are required,
and the fixed seed (`random_state=42`) plus pinned package versions make the results
reproducible run-to-run.

## Reproduce the runs

### 1. Create the environment

With conda or mamba:

```bash
conda env create -f environment.yml     # or: mamba env create -f environment.yml
conda activate mnist-mlp-repro
```

Or with plain virtualenv + pip:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
pip install mlflow==3.1.4 scikit-learn==1.6.1 pandas==2.3.3 numpy==2.0.2
```

### 2. Run the training

```bash
python train.py
```

This trains the six models and logs them to a local `./mlruns` store. Each run prints its
accuracy, and the script ends by printing the best run. Expected best test accuracy is
approximately **0.94**.

### 3. View / compare in the MLflow UI

```bash
mlflow ui --backend-store-uri file:./mlruns --port 5000
```

Open <http://localhost:5000>, select the **`mnist-mlp`** experiment, tick all six runs,
and click **Compare**.

## Try different hyperparameters

To run other (including deliberately worse) configurations, edit the `sweep` list near the
bottom of `train.py` — each tuple is `(hidden_layer_sizes, learning_rate_init)`:

```python
sweep = [
    ((32,), 0.0001),
    ((512, 256), 0.05),
]
```

Then rerun `python train.py`; the new runs are added to the same `mnist-mlp` experiment.
