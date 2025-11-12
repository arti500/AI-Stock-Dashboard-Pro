import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from datetime import datetime, timedelta

# --------------------------------------------
# Title and Description
# --------------------------------------------
st.set_page_config(page_title="AI Stock Dashboard Pro", layout="wide")
st.title("📈 AI Stock Dashboard Pro")
st.write("An AI-powered dashboard that predicts stock prices using LSTM with live market data.")

# --------------------------------------------
# Sidebar Input
# --------------------------------------------
st.sidebar.header("🔍 Input Parameters")
ticker = st.sidebar.text_input("Enter Stock Symbol", value="AAPL")
start_date = st.sidebar.date_input("Start Date", datetime(2020, 1, 1))
end_date = st.sidebar.date_input("End Date", datetime.today())

# --------------------------------------------
# Fetch Stock Data
# --------------------------------------------
@st.cache_data
def load_data(ticker):
    data = yf.download(ticker, start=start_date, end=end_date)
    data.reset_index(inplace=True)
    return data

data = load_data(ticker)
st.subheader(f"📊 Stock Data for {ticker}")
st.dataframe(data.tail())

# --------------------------------------------
# Plot Candlestick Chart
# --------------------------------------------
fig = go.Figure(data=[go.Candlestick(x=data['Date'],
                                     open=data['Open'],
                                     high=data['High'],
                                     low=data['Low'],
                                     close=data['Close'])])
fig.update_layout(title=f"{ticker} Candlestick Chart", xaxis_rangeslider_visible=False)
st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------
# Feature Engineering + Model
# --------------------------------------------
data['Close'] = data['Close'].astype(float)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(np.array(data['Close']).reshape(-1, 1))

train_size = int(len(scaled_data) * 0.80)
train_data, test_data = scaled_data[0:train_size], scaled_data[train_size:len(scaled_data)]

def create_dataset(dataset, time_step=100):
    X, y = [], []
    for i in range(len(dataset) - time_step - 1):
        X.append(dataset[i:(i + time_step), 0])
        y.append(dataset[i + time_step, 0])
    return np.array(X), np.array(y)

time_step = 60
X_train, y_train = create_dataset(train_data, time_step)
X_test, y_test = create_dataset(test_data, time_step)

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# --------------------------------------------
# LSTM Model
# --------------------------------------------
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(time_step, 1)))
model.add(LSTM(50, return_sequences=False))
model.add(Dense(25))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X_train, y_train, batch_size=32, epochs=10, verbose=0)

# --------------------------------------------
# Predictions
# --------------------------------------------
train_predict = model.predict(X_train)
test_predict = model.predict(X_test)

train_predict = scaler.inverse_transform(train_predict)
test_predict = scaler.inverse_transform(test_predict)

# Combine results for visualization
train_plot = np.empty_like(scaled_data)
train_plot[:, :] = np.nan
train_plot[time_step:len(train_predict)+time_step, :] = train_predict

test_plot = np.empty_like(scaled_data)
test_plot[:, :] = np.nan
test_plot[len(train_predict)+(time_step*2)+1:len(scaled_data)-1, :] = test_predict

# --------------------------------------------
# Plot Predictions vs Actual
# --------------------------------------------
fig2 = go.Figure()
fig2.add_trace(go.Scatter(y=scaler.inverse_transform(scaled_data).flatten(), name='Actual'))
fig2.add_trace(go.Scatter(y=train_plot.flatten(), name='Train Prediction'))
fig2.add_trace(go.Scatter(y=test_plot.flatten(), name='Test Prediction'))
fig2.update_layout(title="Actual vs Predicted Prices", xaxis_title="Days", yaxis_title="Price")
st.plotly_chart(fig2, use_container_width=True)

# --------------------------------------------
# Future Prediction (Next 30 Days)
# --------------------------------------------
x_input = test_data[-time_step:].reshape(1, -1)
temp_input = list(x_input)
temp_input = temp_input[0].tolist()

lst_output = []
n_steps = time_step
i = 0
while i < 30:
    if len(temp_input) > n_steps:
        x_input = np.array(temp_input[-n_steps:])
        x_input = x_input.reshape((1, n_steps, 1))
        yhat = model.predict(x_input, verbose=0)
        temp_input.extend(yhat[0].tolist())
        temp_input = temp_input[1:]
        lst_output.extend(yhat.tolist())
        i += 1
    else:
        x_input = x_input.reshape((1, n_steps, 1))
        yhat = model.predict(x_input, verbose=0)
        temp_input.extend(yhat[0].tolist())
        lst_output.extend(yhat.tolist())
        i += 1

future_pred = scaler.inverse_transform(lst_output)

future_dates = pd.date_range(end_date + timedelta(days=1), periods=30)
future_df = pd.DataFrame({'Date': future_dates, 'Predicted Price': future_pred.flatten()})

st.subheader("📅 Next 30 Days Forecast")
st.dataframe(future_df)

fig3 = go.Figure()
fig3.add_trace(go.Scatter(x=future_df['Date'], y=future_df['Predicted Price'], mode='lines+markers', name='Future Prediction'))
fig3.update_layout(title="Next 30 Days Price Forecast", xaxis_title="Date", yaxis_title="Price")
st.plotly_chart(fig3, use_container_width=True)

st.success("✅ Model training & prediction complete! Try changing the ticker to view different stocks.")
