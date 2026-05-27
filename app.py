import streamlit as st
import numpy as np
import pandas as pd
import os
import joblib

from sklearn.ensemble import AdaBoostClassifier
from sklearn.preprocessing import LabelEncoder

# Create models folder
os.makedirs("models", exist_ok=True)

MODEL_PATH = "models/adaboost_classifier.pkl"

ENCODER_PATH = "models/label_encoder.pkl"

# Train model automatically if model missing
if not os.path.exists(MODEL_PATH):

    df = pd.read_csv(
        "data/processed/cleaned_iris.csv"
    )

    encoder = LabelEncoder()

    df["Species"] = encoder.fit_transform(df["Species"])

    X = df.drop("Species", axis=1)

    y = df["Species"]

    model = AdaBoostClassifier(
        n_estimators=20,
        learning_rate=1.0,
        random_state=42
    )

    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)

    joblib.dump(encoder, ENCODER_PATH)

else:
    model = joblib.load(MODEL_PATH)

    encoder = joblib.load(ENCODER_PATH)

# Streamlit UI
st.title("Iris Flower AdaBoost Classification")

st.write(
    "Predict Iris Flower Species"
)

# Inputs
id_value = st.number_input(
    "Id",
    min_value=1
)

sepal_length = st.number_input(
    "Sepal Length Cm"
)

sepal_width = st.number_input(
    "Sepal Width Cm"
)

petal_length = st.number_input(
    "Petal Length Cm"
)

petal_width = st.number_input(
    "Petal Width Cm"
)

# Predict
if st.button("Predict Species"):

    input_data = np.array([[ 
        id_value,
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(input_data)

    predicted_species = encoder.inverse_transform(
        prediction
    )

    st.success(
        f"Predicted Species: {predicted_species[0]}"
    )