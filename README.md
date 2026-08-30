# Q4 — End-to-End Reproducibility Drill (MNIST MLP)

Shared capstone repository for the Module 1 Q4 reproducibility protocol. Partner A trains and
registers a model; Partner B reproduces it from scratch and records whether the result matched.
Each partner's work is separated by commit messages.

## What Partner A did (complete)

- Materialised a fixed 6,000-sample MNIST subset to `data/mnist_subset.npz` and **versioned it with
  DVC** (`data/mnist_subset.npz.dvc`), committed together with the code.
- Trained an `MLPClassifier` (`hidden_layer_sizes=(128,)`, `learning_rate_init=0.01`, `seed=42`) and
  logged the run to MLflow with **params, metrics, the seed, a `git_commit` tag, and the model
  artifact**.
- **Registered** the model as `mnist-mlp` and transitioned it to **Staging**.

### Reference result (compare against this)

| Metric | Value | Tolerance |
|--------|-------|-----------|
| test `accuracy` | **0.9425** | ± 0.01 |
| `f1_macro` | 0.9408 | ± 0.01 |

## What Partner B must do

Reproduce using **only** these steps (no other communication about environment or data):

```bash
# 1. Clone and pin to Partner A's commit
git clone <this-repo-url>
cd <repo>
git checkout <commit-hash>        # the commit tagged in the MLflow run as git_commit

# 2. Fetch the exact dataset from the DVC remote (S3)
dvc pull                          # or: dvc checkout  (if the cache is already present)

# 3. Recreate the environment
conda env create -f environment.yml    # or: mamba env create -f environment.yml
conda activate mnist-mlp-repro
#   (virtualenv alternative: python3.9 -m venv .venv && source .venv/bin/activate
#    && pip install mlflow==3.1.4 scikit-learn==1.6.1 pandas==2.3.3 numpy==2.0.2 'dvc[s3]==3.67.1')

# 4. Rerun the script
python train.py
```

### Log the reproduction note (Partner B, step 4 of the rubric)

After rerunning, record whether your `accuracy` matched the reference within tolerance, in a new
MLflow run note:

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("q4-mnist-mlp")
with mlflow.start_run(run_name="partnerB-repro-note"):
    mlflow.set_tag("mlflow.note.content",
                   "Reproduced accuracy=<your_value>. Matched reference 0.9425 within +/-0.01: YES/NO. "
                   "<explain any discrepancy>")
```

Then commit your note with a clear message identifying it as Partner B's contribution.

## DVC remote

The dataset contents live in an S3 bucket (configured in `.dvc/config`). Partner B needs **read**
access to that bucket to run `dvc pull`. No access to Partner A's machine is required.
