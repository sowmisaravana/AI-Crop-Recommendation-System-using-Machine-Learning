import os
import pickle
import logging

import streamlit as st

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")


def load_model(path):
    """Load the trained model from disk, returning None on failure."""
    if not os.path.exists(path):
        logger.error("Model file not found: %s", path)
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except (pickle.UnpicklingError, EOFError, OSError) as exc:
        logger.error("Failed to load model from %s: %s", path, exc)
        return None


model = load_model(MODEL_PATH)

st.title("🌱 AI Crop Recommendation System")

if model is None:
    st.error(
        "Could not load the prediction model. "
        "Please ensure 'model.pkl' exists and is not corrupted, "
        "then restart the application."
    )
    st.stop()

N = st.number_input("Nitrogen", min_value=0.0)
P = st.number_input("Phosphorus", min_value=0.0)
K = st.number_input("Potassium", min_value=0.0)
temperature = st.number_input("Temperature")
humidity = st.number_input("Humidity", min_value=0.0, max_value=100.0)
ph = st.number_input("pH", min_value=0.0, max_value=14.0)
rainfall = st.number_input("Rainfall", min_value=0.0)

if st.button("Predict"):
    data = [[N, P, K, temperature, humidity, ph, rainfall]]
    try:
        prediction = model.predict(data)
    except Exception as exc:
        logger.error("Prediction failed for input %s: %s", data, exc)
        st.error(f"Prediction failed: {exc}")
    else:
        st.success(f"Recommended Crop: {prediction[0]}")