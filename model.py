import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from utils import DATA_PATH, save_model, prepare_features

# Step 1: Load dataset
data = pd.read_csv(DATA_PATH)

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
sample = prepare_features(90, 40, 40, 25, 80, 6.5, 200)
prediction = model.predict(sample)
print("Predicted Crop:", prediction[0])

# Step 8: Save model
save_model(model)
