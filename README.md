# Insurance Charges – MLOps Pipeline

A GitHub Actions pipeline that cleans the data, trains and tests a Linear Regression model
that predicts yearly medical insurance charges, bakes the model into a Docker image, pushes it
to Docker Hub, and deploys it as a Flask app on a Google Cloud VM.

- **Model:** Linear Regression (scikit-learn)
- **Inputs:** age, sex, BMI, children, smoker, region
- **Output:** predicted yearly charges ($)
- **Data:** Medical Cost Personal dataset, 1,338 rows

## Pipeline stages

| Stage | Workflow |
|---|---|
| Continuous integration | ci.yml: tests and build check on feature pushes and pull requests |
| Preprocessing > training/testing > delivery > deployment | "ml-pipeline.yml" runs on every merge to "main" |
| Continuous training | "retrain.yml": weekly or manual retrain |

## Branching

"feature/*" > pull request into "develop" > pull request into "main" > pipeline deploys.

## Run locally

    pip install -r requirements.txt
    python src/preprocess.py
    python src/train.py
    pytest tests/
    python app/app.py