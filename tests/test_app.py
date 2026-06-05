"""Unit tests for the Streamlit application logic (app.py).

Covers: model loading, prediction via the pickled model, input
validation, edge-case inputs, and batch prediction consistency.
"""

import os
import pickle

import numpy as np
import pytest

MODEL_PATH = os.path.join(
    os.path.dirname(__file__), os.pardir, "model.pkl"
)

EXPECTED_CROPS = {
    "apple", "banana", "blackgram", "chickpea", "coconut", "coffee",
    "cotton", "grapes", "jute", "kidneybeans", "lentil", "maize",
    "mango", "mothbeans", "mungbean", "muskmelon", "orange", "papaya",
    "pigeonpeas", "pomegranate", "rice", "watermelon",
}

RICE_SAMPLE = [90, 42, 43, 20.88, 82.0, 6.5, 202.94]
APPLE_SAMPLE = [20, 125, 200, 22.0, 92.0, 5.5, 110.0]


@pytest.fixture
def model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


# ── Model loading ────────────────────────────────────────────────────

class TestModelLoading:
    def test_model_file_exists(self):
        assert os.path.isfile(MODEL_PATH)

    def test_model_unpickles(self, model):
        assert model is not None

    def test_model_has_predict(self, model):
        assert hasattr(model, "predict")

    def test_model_has_predict_proba(self, model):
        assert hasattr(model, "predict_proba")


# ── Prediction correctness ───────────────────────────────────────────

class TestPredictionCorrectness:
    def test_rice_sample(self, model):
        pred = model.predict([RICE_SAMPLE])
        assert pred[0] == "rice"

    def test_prediction_is_valid_crop(self, model):
        pred = model.predict([RICE_SAMPLE])
        assert pred[0] in EXPECTED_CROPS

    def test_prediction_returns_string(self, model):
        pred = model.predict([RICE_SAMPLE])
        assert isinstance(pred[0], str)


# ── Input edge cases ─────────────────────────────────────────────────

class TestInputEdgeCases:
    def test_zero_inputs(self, model):
        sample = [[0, 0, 0, 0, 0, 0, 0]]
        pred = model.predict(sample)
        assert pred[0] in EXPECTED_CROPS

    def test_high_nutrient_values(self, model):
        sample = [[200, 200, 200, 40, 99, 9, 500]]
        pred = model.predict(sample)
        assert pred[0] in EXPECTED_CROPS

    def test_float_inputs(self, model):
        sample = [[90.5, 42.3, 43.1, 20.87, 82.0, 6.502, 202.93]]
        pred = model.predict(sample)
        assert pred[0] in EXPECTED_CROPS

    def test_integer_inputs(self, model):
        sample = [[90, 42, 43, 21, 82, 7, 203]]
        pred = model.predict(sample)
        assert pred[0] in EXPECTED_CROPS

    def test_wrong_feature_count_raises(self, model):
        sample = [[90, 42, 43]]
        with pytest.raises(ValueError):
            model.predict(sample)


# ── Batch predictions ────────────────────────────────────────────────

class TestBatchPredictions:
    def test_batch_output_shape(self, model):
        samples = [RICE_SAMPLE, APPLE_SAMPLE, [60, 55, 44, 23, 82, 7.8, 264]]
        preds = model.predict(samples)
        assert len(preds) == 3

    def test_batch_all_valid_crops(self, model):
        samples = [RICE_SAMPLE, APPLE_SAMPLE, [60, 55, 44, 23, 82, 7.8, 264]]
        preds = model.predict(samples)
        for p in preds:
            assert p in EXPECTED_CROPS

    def test_deterministic_predictions(self, model):
        preds1 = model.predict([RICE_SAMPLE])
        preds2 = model.predict([RICE_SAMPLE])
        assert preds1[0] == preds2[0]


# ── Probability outputs ──────────────────────────────────────────────

class TestProbabilityOutputs:
    def test_predict_proba_sums_to_one(self, model):
        proba = model.predict_proba([RICE_SAMPLE])
        assert abs(proba.sum() - 1.0) < 1e-6

    def test_predict_proba_nonnegative(self, model):
        proba = model.predict_proba([RICE_SAMPLE])
        assert (proba >= 0).all()

    def test_top_class_matches_predict(self, model):
        pred = model.predict([RICE_SAMPLE])[0]
        proba = model.predict_proba([RICE_SAMPLE])[0]
        top_idx = np.argmax(proba)
        assert model.classes_[top_idx] == pred
