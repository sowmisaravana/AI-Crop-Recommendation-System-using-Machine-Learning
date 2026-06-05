"""Unit tests for the model training pipeline (model.py).

Covers: dataset loading/integrity, train-test split, model fitting,
accuracy threshold, prediction output, and pickle serialization.
"""

import os
import pickle
import tempfile

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join(
    os.path.dirname(__file__), os.pardir, "Crop_recommendation.csv"
)

EXPECTED_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
EXPECTED_LABEL = "label"

EXPECTED_CROPS = {
    "apple", "banana", "blackgram", "chickpea", "coconut", "coffee",
    "cotton", "grapes", "jute", "kidneybeans", "lentil", "maize",
    "mango", "mothbeans", "mungbean", "muskmelon", "orange", "papaya",
    "pigeonpeas", "pomegranate", "rice", "watermelon",
}


# ── Dataset integrity ────────────────────────────────────────────────

class TestDatasetIntegrity:
    @pytest.fixture(autouse=True)
    def load_data(self):
        self.df = pd.read_csv(DATA_PATH)

    def test_file_exists(self):
        assert os.path.isfile(DATA_PATH)

    def test_row_count(self):
        assert len(self.df) == 2200

    def test_columns_present(self):
        for col in EXPECTED_FEATURES + [EXPECTED_LABEL]:
            assert col in self.df.columns

    def test_no_missing_values(self):
        assert self.df.isnull().sum().sum() == 0

    def test_label_values(self):
        assert set(self.df[EXPECTED_LABEL].unique()) == EXPECTED_CROPS

    def test_feature_dtypes_numeric(self):
        for col in EXPECTED_FEATURES:
            assert pd.api.types.is_numeric_dtype(self.df[col])

    def test_feature_ranges_positive(self):
        for col in EXPECTED_FEATURES:
            assert self.df[col].min() >= 0, f"{col} has negative values"

    def test_ph_within_bounds(self):
        assert self.df["ph"].max() <= 14, "pH should not exceed 14"


# ── Train / test split ───────────────────────────────────────────────

class TestTrainTestSplit:
    @pytest.fixture(autouse=True)
    def split_data(self):
        df = pd.read_csv(DATA_PATH)
        X = df.drop(EXPECTED_LABEL, axis=1)
        y = df[EXPECTED_LABEL]
        self.X_train, self.X_test, self.y_train, self.y_test = (
            train_test_split(X, y, test_size=0.2, random_state=42)
        )

    def test_train_size(self):
        assert len(self.X_train) == 1760

    def test_test_size(self):
        assert len(self.X_test) == 440

    def test_no_data_leakage(self):
        train_idx = set(self.X_train.index)
        test_idx = set(self.X_test.index)
        assert train_idx.isdisjoint(test_idx)

    def test_label_distribution_preserved(self):
        train_labels = set(self.y_train.unique())
        test_labels = set(self.y_test.unique())
        assert test_labels.issubset(train_labels)


# ── Model training & accuracy ────────────────────────────────────────

class TestModelTraining:
    @pytest.fixture(autouse=True)
    def train_model(self):
        df = pd.read_csv(DATA_PATH)
        X = df.drop(EXPECTED_LABEL, axis=1)
        y = df[EXPECTED_LABEL]
        self.X_train, self.X_test, self.y_train, self.y_test = (
            train_test_split(X, y, test_size=0.2, random_state=42)
        )
        self.model = RandomForestClassifier(random_state=42)
        self.model.fit(self.X_train, self.y_train)

    def test_model_is_fitted(self):
        assert hasattr(self.model, "classes_")

    def test_accuracy_above_threshold(self):
        accuracy = self.model.score(self.X_test, self.y_test)
        assert accuracy >= 0.85, f"Accuracy {accuracy:.2%} below 85%"

    def test_predicts_all_classes(self):
        preds = set(self.model.predict(self.X_test))
        assert preds.issubset(EXPECTED_CROPS)

    def test_predict_returns_single_label(self):
        sample = [[90, 40, 40, 25, 80, 6.5, 200]]
        pred = self.model.predict(sample)
        assert len(pred) == 1
        assert pred[0] in EXPECTED_CROPS

    def test_predict_proba_shape(self):
        sample = [[90, 40, 40, 25, 80, 6.5, 200]]
        proba = self.model.predict_proba(sample)
        assert proba.shape == (1, len(self.model.classes_))

    def test_predict_proba_sums_to_one(self):
        sample = [[90, 40, 40, 25, 80, 6.5, 200]]
        proba = self.model.predict_proba(sample)
        assert abs(proba.sum() - 1.0) < 1e-6

    def test_feature_importances(self):
        importances = self.model.feature_importances_
        assert len(importances) == len(EXPECTED_FEATURES)
        assert all(i >= 0 for i in importances)


# ── Model serialization ──────────────────────────────────────────────

class TestModelSerialization:
    @pytest.fixture(autouse=True)
    def setup(self):
        df = pd.read_csv(DATA_PATH)
        X = df.drop(EXPECTED_LABEL, axis=1)
        y = df[EXPECTED_LABEL]
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        self.model = RandomForestClassifier(random_state=42)
        self.model.fit(X_train, y_train)

    def test_pickle_roundtrip(self):
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            pickle.dump(self.model, f)
            tmp_path = f.name

        try:
            with open(tmp_path, "rb") as f:
                loaded = pickle.load(f)
            sample = [[90, 40, 40, 25, 80, 6.5, 200]]
            assert (
                self.model.predict(sample)[0] == loaded.predict(sample)[0]
            )
        finally:
            os.unlink(tmp_path)

    def test_saved_model_file_exists(self):
        model_path = os.path.join(
            os.path.dirname(__file__), os.pardir, "model.pkl"
        )
        assert os.path.isfile(model_path)

    def test_saved_model_loadable(self):
        model_path = os.path.join(
            os.path.dirname(__file__), os.pardir, "model.pkl"
        )
        with open(model_path, "rb") as f:
            loaded = pickle.load(f)
        assert hasattr(loaded, "predict")

    def test_saved_model_predicts(self):
        model_path = os.path.join(
            os.path.dirname(__file__), os.pardir, "model.pkl"
        )
        with open(model_path, "rb") as f:
            loaded = pickle.load(f)
        sample = [[90, 40, 40, 25, 80, 6.5, 200]]
        pred = loaded.predict(sample)
        assert pred[0] in EXPECTED_CROPS
