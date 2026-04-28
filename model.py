import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Step 1: Load dataset
data = pd.read_csv("data/Crop_recommendation.csv")

# Step 2: Split features and target
X = data.drop("label", axis=1)   # inputs
y = data["label"]                # output

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Create model
model = RandomForestClassifier()


# Step 5: Train model
model.fit(X_train, y_train)

# Step 6: Check accuracy
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

# Step 7: Test prediction
sample = [[90, 40, 40, 25, 80, 6.5, 200]]
prediction = model.predict(sample)

print("Predicted Crop:", prediction[0])

import pickle

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)