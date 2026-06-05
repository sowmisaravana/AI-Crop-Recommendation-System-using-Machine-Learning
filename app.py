import streamlit as st

from utils import load_model, prepare_features, FEATURE_NAMES

model = load_model()

st.title("AI Crop Recommendation System")

N = st.number_input(FEATURE_NAMES[0])
P = st.number_input(FEATURE_NAMES[1])
K = st.number_input(FEATURE_NAMES[2])
temperature = st.number_input(FEATURE_NAMES[3])
humidity = st.number_input(FEATURE_NAMES[4])
ph = st.number_input(FEATURE_NAMES[5])
rainfall = st.number_input(FEATURE_NAMES[6])

if st.button("Predict"):
    data = prepare_features(N, P, K, temperature, humidity, ph, rainfall)
    prediction = model.predict(data)
    st.success(f"Recommended Crop: {prediction[0]}")
