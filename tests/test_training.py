"""Checks on the saved model and metrics that the app ships with."""
import json

import joblib
import pytest
import sklearn

from asd.config import DATA_PATH, METRICS_PATH, MODEL_PATH
from asd.data import FEATURES, SCORE_COLS, TARGET, load_dataset


@pytest.fixture(scope="module")
def bundle():
    if joblib.load(MODEL_PATH)["metrics"]["sklearn_version"] != sklearn.__version__:
        pytest.skip("saved with another scikit-learn version")
    return joblib.load(MODEL_PATH)


def test_saved_model_follows_the_current_cutoff(bundle):
    df = load_dataset(DATA_PATH)
    at_cutoff = df[df[SCORE_COLS].sum(axis=1) == 6]
    assert bundle["model"].predict(at_cutoff[FEATURES]).mean() > 0.95


def test_no_test_person_was_also_in_the_training_data(bundle):
    df = load_dataset(DATA_PATH)
    rows = df[FEATURES].astype(str).agg("|".join, axis=1)
    test, train = rows.loc[bundle["test_index"]], rows.loc[bundle["train_index"]]
    assert not set(test) & set(train)
    assert len(test) == bundle["metrics"]["n_test"] and len(train) == bundle["metrics"]["n_train"]


def test_metrics_file_matches_the_saved_model(bundle):
    assert json.loads(METRICS_PATH.read_text()) == bundle["metrics"]
