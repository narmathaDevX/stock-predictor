import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from keras.models import load_model
from src.preprocessing import load_data, add_indicators, scale_data, create_sequences

st.title("📈 Stock Price Prediction using LSTM")

stock = st.text_input("Enter Stock Symbol", "AAPL")

if st.button("Predict"):

    df = load_data(stock)
    df = add_indicators(df)

    scaled, scaler = scale_data(df)

    X, y = create_sequences(scaled)
    X = np.array(X)

    model = load_model("model.h5")  # or model.keras if you changed

    predictions = model.predict(X)

    plt.figure(figsize=(10,5))
    plt.plot(y, label="Actual")
    plt.plot(predictions, label="Predicted")
    plt.legend()

    st.pyplot(plt)