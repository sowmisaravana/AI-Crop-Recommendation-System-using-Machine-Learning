import pickle

MODEL_PATH = "model.pkl"
DATA_PATH = "Crop_recommendation.csv"
FEATURE_NAMES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def save_model(model, path=MODEL_PATH):
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path=MODEL_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def prepare_features(n, p, k, temperature, humidity, ph, rainfall):
    return [[n, p, k, temperature, humidity, ph, rainfall]]
