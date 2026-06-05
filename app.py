import hashlib
import sys

import joblib
import streamlit as st

EXPECTED_MODEL_HASH = "2d692999ba45781b5028f87420d4408b9d732a8a01be891d96df0c4dd033f559"
MODEL_PATH = "model.joblib"


def verify_model_integrity(path: str, expected_hash: str) -> None:
    """Verify the model file has not been tampered with."""
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    if sha256.hexdigest() != expected_hash:
        st.error("Model integrity check failed. The model file may have been tampered with.")
        sys.exit(1)


verify_model_integrity(MODEL_PATH, EXPECTED_MODEL_HASH)
model = joblib.load(MODEL_PATH)

st.title("AI Crop Recommendation System")

N = st.number_input("Nitrogen", min_value=0.0, max_value=300.0, value=0.0)
P = st.number_input("Phosphorus", min_value=0.0, max_value=300.0, value=0.0)
K = st.number_input("Potassium", min_value=0.0, max_value=300.0, value=0.0)
temperature = st.number_input("Temperature", min_value=-10.0, max_value=60.0, value=25.0)
humidity = st.number_input("Humidity", min_value=0.0, max_value=100.0, value=50.0)
ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=7.0)
rainfall = st.number_input("Rainfall", min_value=0.0, max_value=500.0, value=100.0)

if st.button("Predict"):
    data = [[N, P, K, temperature, humidity, ph, rainfall]]
    prediction = model.predict(data)
    st.success(f"Recommended Crop: {prediction[0]}")
