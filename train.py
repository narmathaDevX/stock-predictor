from src.preprocessing import load_data, add_indicators, scale_data, create_sequences
from src.model import build_model
import numpy as np

# 1. Load data
df = load_data("AAPL")

# 2. Add indicators
df = add_indicators(df)

# 3. Scale data
scaled, scaler = scale_data(df)

# 4. Create sequences
X, y = create_sequences(scaled)

X, y = np.array(X), np.array(y)

# 5. Train-test split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 6. Build model
model = build_model((X_train.shape[1], X_train.shape[2]))

# 7. Train model
model.fit(X_train, y_train, epochs=10, batch_size=32)

# 8. Save model
model.save("model.keras")

print("Training complete ✅")