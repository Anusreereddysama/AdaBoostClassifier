import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# Create models folder
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv(
    "data/processed/cleaned_iris.csv"
)

# Encode target column
encoder = LabelEncoder()

df["Species"] = encoder.fit_transform(df["Species"])

# Features and target
X = df.drop("Species", axis=1)

y = df["Species"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = AdaBoostClassifier(
    n_estimators=50,
    learning_rate=1.0,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy}")

print(classification_report(y_test, predictions))

# Save model
joblib.dump(
    model,
    "models/adaboost_classifier.pkl"
)

# Save encoder
joblib.dump(
    encoder,
    "models/label_encoder.pkl"
)

print("Model saved successfully!")