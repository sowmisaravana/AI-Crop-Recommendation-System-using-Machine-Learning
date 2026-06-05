import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

data = pd.read_csv("Crop_recommendation.csv")

X = data.drop("label", axis=1)
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

sample = [[90, 40, 40, 25, 80, 6.5, 200]]
prediction = model.predict(sample)
print("Predicted Crop:", prediction[0])

with open("model.joblib", "wb") as f:
    joblib.dump(model, f)
