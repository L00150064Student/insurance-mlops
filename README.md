# Insurance Charges – MLOps Pipeline

A machine learning pipeline built with GitHub Actions. It cleans the data, trains and tests a
Linear Regression model that predicts yearly medical insurance charges, bakes the model into a
Docker image, pushes it to Docker Hub, and deploys it as a Flask app on a Google Cloud VM.

- **Model:** Linear Regression (scikit-learn), with one-hot encoding of the text columns
- **Inputs:** age, sex, BMI, number of children, smoker (yes/no), region
- **Output:** predicted yearly insurance charges ($)
- **Data:** the public Medical Cost Personal dataset, 1,338 rows (`data/raw/insurance.csv`)
- **Current test results:** R² 0.807, MAE $4,177 (80/20 split, random_state 42)

## Pipeline

```
 feature/* ──PR──► develop ──PR──► main
     │               │              │
     └──── ci.yml ───┘              └── ml-pipeline.yml
     tests + build check                 preprocess ─► train/test ─► deliver ─► deploy
                                         (ubuntu)      (ubuntu,       (Docker    (self-hosted
                                                        quality gate)  Hub)       runner on VM)
                     retrain.yml (weekly schedule or manual) ──► reuses ml-pipeline.yml
```

| Stage | Where | What happens |
|---|---|---|
| Continuous Integration | `ci.yml` | Unit tests, pipeline scripts run end to end, Docker build check. Runs on pushes to `feature/*` and PRs into `develop`/`main` |
| Data acquisition & preprocessing | `ml-pipeline.yml` → `preprocess` | `src/preprocess.py` validates columns, tidies text, removes duplicates/invalid rows; fails if >10% of rows are lost |
| Model training & testing | `ml-pipeline.yml` → `train` | `src/train.py` trains on 80%, tests on 20%, logs params and metrics to MLflow; **fails if R² < 0.70** |
| Continuous delivery | `ml-pipeline.yml` → `deliver` | Model is **baked** into the image, tagged with the git commit and `latest`, pushed to Docker Hub |
| Model deployment | `ml-pipeline.yml` → `deploy` | Self-hosted runner on the Google VM pulls the image, replaces the container, checks `/health` |
| Continuous training | `retrain.yml` | Weekly schedule or manual trigger reruns the whole pipeline; new data merged into `main` also retrains |

## Branching strategy

| Branch | Purpose | Rules |
|---|---|---|
| `main` | What is deployed. Every merge runs the full pipeline | Changes only by pull request; CI must pass |
| `develop` | Integration: finished features are combined and tested here | Changes by pull request; CI runs |
| `feature/<name>` | One change each (code, new data, model change) | CI runs on every push |

Flow: `feature/*` → PR into `develop` → PR into `main` → pipeline deploys.

## Repository layout

```
.github/workflows/  ci.yml, ml-pipeline.yml, retrain.yml
data/raw/           insurance.csv (raw data)
src/                preprocess.py (stage 1), train.py (stage 2)
app/                app.py (Flask API) + templates/
tests/              test_pipeline.py (run by CI)
Dockerfile          serving image (model baked in)
requirements.txt    pipeline libraries; requirements-app.txt = app libraries
```

## Setup checklist

### 1. GitHub repository
1. Create a **public** repo called `insurance-mlops` on your personal GitHub account and push these files to `main`.
2. Create the `develop` branch: on GitHub, click the branch menu, type `develop`, **Create branch**.
3. **Settings → Branches → Add branch ruleset** (or classic rule) for `main`: require a pull request before merging, and require the `test` status check to pass.

### 2. Docker Hub secrets (as in the Week 8 tutorial)
1. Docker Hub → Account settings → Personal access tokens → create one with Read & Write.
2. GitHub repo → **Settings → Secrets and variables → Actions → New repository secret**:
   - `DOCKER_HUB_USERNAME` = your Docker Hub username
   - `DOCKER_HUB_ACCESS_TOKEN` = the token

### 3. Self-hosted runner on the Google VM
1. Start the VM, open SSH. As **your own user**, install the library the runner needs:
   ```
   sudo dnf install -y libicu
   ```
2. Free memory and port 5000:
   ```
   su docker
   kind get clusters          # delete any with: kind delete cluster --name <name>
   docker ps                  # remove anything on port 5000: docker rm -f <name>
   ```
3. GitHub repo → **Settings → Actions → Runners → New self-hosted runner → Linux, x64**. As the
   **docker** user, run the commands GitHub shows, in a folder in the docker user's home:
   ```
   cd ~
   mkdir actions-runner && cd actions-runner
   # paste GitHub's "Download" commands (curl ... and tar ...)
   # paste GitHub's "Configure" command (./config.sh --url ... --token ...), press Enter for every default
   ./run.sh
   ```
   Leave this SSH window open: it shows "Listening for Jobs" and picks up the deploy job.
   The runner runs as the docker user, so it can run Docker commands.

### 4. First run
1. Push to `main` (or Actions → ML Pipeline → **Run workflow**). All four jobs should go green.
2. In Remote Desktop → Firefox on the VM: `http://localhost:5000` (form) and
   `http://localhost:5000/health` (version and test scores).

### 5. Demonstrate the branching flow
```
git checkout -b feature/update-readme
# make a small change, commit, push
```
Open a PR into `develop` (CI runs), merge, then a PR from `develop` into `main` (CI runs again),
merge → ML Pipeline runs and deploys. `/health` then shows the new commit as `model_version`.

### 6. Demonstrate continuous training
Actions → **Retrain Model** → Run workflow → enter a reason. It reruns the pipeline; the
deployed `model_version` changes to the latest commit.

## Run locally (optional)
```
pip install -r requirements.txt
python src/preprocess.py
python src/train.py
pytest tests/
python app/app.py      # http://localhost:5000
```

## MLflow results
Each `train` job uploads an `mlflow-run` artifact (the tracking database and model). Download it
from the workflow run page, unzip, then `mlflow ui --backend-store-uri sqlite:///mlflow.db` to see
the run's parameters (model_type, test_size, random_state, min_r2_gate, train_rows) and
metrics (r2, mae). The same metrics appear in the run summary on the Actions page.

## AI usage
TBD: your own statement of where AI tools were used (the brief asks for an AI summary).
