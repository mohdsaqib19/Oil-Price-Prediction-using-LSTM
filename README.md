# 🛢️ Oil Price Prediction using LSTM

A beginner-friendly Deep Learning project that uses an **LSTM (Long Short-Term Memory)** neural network to predict future **Crude Oil Close prices** based on historical data.

Built with **TensorFlow/Keras**, visualized with **Matplotlib**, and deployed as an interactive **Streamlit web app**.

---
## 📊 Dataset

The dataset contains historical **Crude Oil prices** with the following columns:

| Column | Description |
|---|---|
| `Date` | Trading date |
| `Open` | Opening price (USD) |
| `High` | Highest price of the day (USD) |
| `Low` | Lowest price of the day (USD) |
| `Close` | Closing price (USD) — **target variable** |
| `Volume` | Number of contracts traded |
| `Daily_Return_%` | Percentage return vs previous day |
| `Intraday_Volatility` | High − Low price range |

> Dataset covers **6,435 trading days** from August 2000 onwards.

---
## 🧠 Model Architecture

```
Input Shape → (60 timesteps × 1 feature)
        ↓
  LSTM(64 units, return_sequences=True)
        ↓
    Dropout(0.2)
        ↓
  LSTM(32 units, return_sequences=False)
        ↓
    Dropout(0.2)
        ↓
    Dense(1)  →  Predicted Close Price
```

| Hyperparameter     | Value                    |
| ------------------ | ------------------------ |
| Sequence Length    | 60 days                  |
| Train / Test Split | 80% / 20%                |
| Loss Function      | Mean Squared Error (MSE) |
| Optimizer          | Adam                     |
| Early Stopping     | Patience = 8 epochs      |
| Epochs (max)       | 50                       |

---
