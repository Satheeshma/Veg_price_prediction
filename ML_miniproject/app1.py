import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
from datetime import datetime

# =========================
# Load dataset ONCE
# =========================
DATASET_PATH = "vegetable_prices_3years.csv"

df = pd.read_csv(DATASET_PATH)
df["Date"] = pd.to_datetime(df["Date"])

# =========================
# Create time-series sequences
# =========================
def create_sequences(data, seq_length=10):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)

# =========================
# Train XGBoost model
# =========================
def train_model(product_name):
    product_data = df[df["Product_Name"] == product_name].sort_values("Date")

    if product_data.empty:
        raise ValueError(f"No data available for '{product_name}'")

    scaler = MinMaxScaler()
    product_data["Price"] = scaler.fit_transform(product_data[["Price"]])

    prices = product_data["Price"].values.reshape(-1, 1)

    X, y = create_sequences(prices, seq_length=10)
    if len(X) == 0:
        raise ValueError("Not enough data to train the model")

    X = X.reshape(X.shape[0], -1)

    model = XGBRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        objective="reg:squarederror"
    )

    model.fit(X, y)

    return model, scaler, prices, product_data

# =========================
# Predict past or future price
# =========================
def predict_price(product_name, input_date):
    model, scaler, prices, product_data = train_model(product_name)

    input_date = datetime.strptime(input_date, "%Y-%m-%d")
    last_known_date = product_data["Date"].max()
    first_known_date = product_data["Date"].min()

    # ---- Past date ----
    if first_known_date <= input_date <= last_known_date:
        past_price = product_data.loc[
            product_data["Date"] == input_date, "Price"
        ]

        if not past_price.empty:
            return round(
                scaler.inverse_transform([[past_price.values[0]]])[0][0], 2
            )
        else:
            raise ValueError("Data not available for the selected date")

    # ---- Future date ----
    days_ahead = (input_date - last_known_date).days
    if days_ahead <= 0:
        raise ValueError("Invalid date")

    last_sequence = prices[-10:].reshape(1, -1)

    for _ in range(days_ahead):
        predicted = model.predict(last_sequence)
        last_sequence = np.append(
            last_sequence[:, 1:], predicted.reshape(1, 1), axis=1
        )

    predicted_price = scaler.inverse_transform(
        predicted.reshape(-1, 1)
    )[0][0]

    return round(predicted_price, 2)

# =========================
# Calculate model accuracy
# =========================
def calculate_accuracy(product_name):
    model, scaler, prices, _ = train_model(product_name)

    if len(prices) < 20:
        return None

    test_size = max(1, int(0.2 * len(prices)))
    X_test, y_test = create_sequences(prices, seq_length=10)

    if len(X_test) == 0:
        return None

    X_test = X_test[-test_size:].reshape(test_size, -1)
    y_test = y_test[-test_size:]

    y_pred = model.predict(X_test)

    y_test_original = scaler.inverse_transform(y_test.reshape(-1, 1))
    y_pred_original = scaler.inverse_transform(y_pred.reshape(-1, 1))

    r2 = r2_score(y_test_original, y_pred_original)
    return round(r2 * 100, 2)

# =========================
# API helper: prediction
# =========================
async def response_data(request):
    try:
        product = request["product"]
        date = request["date"]

        predicted_price = float(predict_price(product, date))
        accuracy = calculate_accuracy(product)

        return {
            "Price": f"₹{predicted_price:.2f}",
            "Accuracy": f"{accuracy}%"
        }

    except Exception as e:
        return {
            "Price": f"Error: {str(e)}",
            "Accuracy": "N/A"
        }

# =========================
# API helper: vegetable list
# =========================
async def vegetables():
    veg_list = sorted(df["Product_Name"].unique().tolist())
    return veg_list
