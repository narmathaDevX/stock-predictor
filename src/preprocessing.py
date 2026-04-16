import yfinance as yf
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from sklearn.preprocessing import MinMaxScaler

# Load stock data
def load_data(stock="AAPL"):
    df = yf.download(stock, start="2015-01-01", end="2024-01-01")

    # Fix multi-index columns (VERY IMPORTANT)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df

# Add technical indicators
def add_indicators(df):
    df['EMA'] = EMAIndicator(df['Close'], window=14).ema_indicator()
    df['RSI'] = RSIIndicator(df['Close'], window=14).rsi()
    df = df.dropna()
    return df

# Scale features
def scale_data(df):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[['Close', 'EMA', 'RSI']])
    return scaled, scaler

# Create sequences for LSTM
def create_sequences(data, seq_length=60):
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i])
        y.append(data[i][0])  # Close price
    return X, y