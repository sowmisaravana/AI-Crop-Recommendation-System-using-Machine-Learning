import os
import sys
import pickle
import logging

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EXPECTED_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"
DATASET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "Crop_recommendation.csv"
)
MODEL_OUTPUT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "model.pkl"
)


def load_dataset(path):
    """Load and validate the crop recommendation dataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)

    missing_cols = [
        c for c in EXPECTED_FEATURES + [TARGET_COLUMN] if c not in data.columns
    ]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    if data.empty:
        raise ValueError("Dataset is empty")

    return data


def train_model(data):
    """Train a RandomForestClassifier and return the model with its accuracy."""
    X = data[EXPECTED_FEATURES]
    y = data[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)
    return model, accuracy


def save_model(model, path):
    """Persist the trained model to disk."""
    try:
        with open(path, "wb") as f:
            pickle.dump(model, f)
    except OSError as exc:
        raise OSError(f"Failed to save model to {path}: {exc}") from exc

    logger.info("Model saved to %s", path)


def main():
    try:
        data = load_dataset(DATASET_PATH)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Dataset error: %s", exc)
        sys.exit(1)

    logger.info("Dataset loaded: %d rows", len(data))

    model, accuracy = train_model(data)
    logger.info("Model Accuracy: %.4f", accuracy)

    sample = [[90, 40, 40, 25, 80, 6.5, 200]]
    prediction = model.predict(sample)
    logger.info("Predicted Crop: %s", prediction[0])

    try:
        save_model(model, MODEL_OUTPUT_PATH)
    except OSError as exc:
        logger.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()