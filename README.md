# 📈 Stock Price Prediction using LSTM

## 🚀 Overview
This project predicts stock prices using a Long Short-Term Memory (LSTM) neural network. It leverages historical stock data along with technical indicators to forecast future prices.

---

## 🧠 Key Features
- Time series prediction using LSTM
- Feature engineering with technical indicators (EMA, RSI)
- Data normalization using MinMaxScaler
- Interactive web app using Streamlit
- Real-time stock data using yFinance API

---

## 🛠️ Tech Stack
- Python
- TensorFlow / Keras
- Pandas, NumPy
- Scikit-learn
- Streamlit
- yFinance
- TA (Technical Analysis Library)

---

## ▶️ How to Run

### 1. Clone the repository

git clone <your-repo-link>
cd stock-predictor

### 2. Create virtual environment

python3 -m venv venv
source venv/bin/activate

### 3. Install dependencies
pip install -r requirements.txt

### 4. Train the model
python train.py

### 5. Run the app
streamlit run app/app.py

---

### 📊 Output

The application provides a visualization comparing actual stock prices with predicted values using an LSTM model.

---

### 📌 Future Improvements
Integrate sentiment analysis from financial news
Add GRU model comparison
Deploy on cloud (Streamlit Cloud / AWS)
Add multiple stock comparison

---

### 👩‍💻 Author

Narmatha N