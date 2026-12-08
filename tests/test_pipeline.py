"""
Tests run by the CI workflow on every pull request.
They use small in-memory data, so they run in seconds without training on
the full dataset.
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from preprocess import clean          # noqa: E402
from train import build_model         # noqa: E402

SAMPLE = pd.DataFrame({
    "age":      [19, 18, 28, 33, 33, 200],
    "sex":      ['"Female"', "male", "MALE ", "male", "male", "female"],
    "bmi":      [27.9, 33.77, 33.0, 22.7, 22.7, 30.0],
    "children": [0, 1, 3, 0, 0, 1],
    "smoker":   ["yes", "no", "no", "no", "no", "no"],
    "region":   ["southwest", "southeast", "southeast", "northwest", "northwest", "northeast"],
    "charges":  [16884.92, 1725.55, 4449.46, 21984.47, 21984.47, 5000.0],
})


def test_clean_fixes_text_values():
    out = clean(SAMPLE)
    assert set(out["sex"]) == {"female", "male"}     # quotes, spaces, capitals removed


def test_clean_removes_duplicates_and_bad_rows():
    out = clean(SAMPLE)
    assert len(out) == 4                              # 1 duplicate + age 200 removed


def test_model_trains_and_predicts():
    data = clean(SAMPLE)
    model = build_model()
    model.fit(data.drop(columns="charges"), data["charges"])
    row = pd.DataFrame([{"age": 40, "sex": "male", "bmi": 30.0, "children": 2,
                         "smoker": "no", "region": "northeast"}])
    assert model.predict(row).shape == (1,)
