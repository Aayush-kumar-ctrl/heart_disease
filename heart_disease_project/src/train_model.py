import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
data = pd.read_csv("data/heart.csv")

# Fix column names
data.columns = data.columns.str.replace(" ", "_")

# Convert categorical text to numbers
data = pd.get_dummies(data, drop_first=True)

# Features and target
X = data.drop("Heart_Disease", axis=1)
y = data["Heart_Disease"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

# Accuracy
# Accuracy
acc = accuracy_score(y_test, pred)
print("Model Accuracy:", acc)

joblib.dump(model, "models/heart_model.pkl")
joblib.dump(X.columns, "models/model_columns.pkl")

print("Model saved successfully!")

# -------------------------------
# Feature Importance Graph
# -------------------------------

import matplotlib.pyplot as plt

importances = model.feature_importances_
features = X.columns

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importances
})

importance_df = importance_df.sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10,6))
plt.barh(importance_df["Feature"], importance_df["Importance"])
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Feature Importance for Heart Disease Prediction")
plt.gca().invert_yaxis()

plt.show()