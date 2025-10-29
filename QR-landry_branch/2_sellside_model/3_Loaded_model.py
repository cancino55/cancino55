import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib, xgboost as xgb, yfinance as yf
from datetime import datetime, timedelta

sell_model = joblib.load("./Daniel's Code/nvda_sell_model.joblib")

def predict_sell_signal(ticker="NVDA", start_date=None, end_date=None, days_back=60, prob_threshold=0.75):
    if end_date is None:
        end_date = datetime.now()
    else:
        end_date = pd.to_datetime(end_date)
    if start_date is None:
        start_date = end_date - timedelta(days=days_back)
    else:
        start_date = pd.to_datetime(start_date)

    stock = yf.Ticker(ticker)
    df = stock.history(start=start_date, end=end_date).reset_index()
    df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)

    df['MA_25'] = df['Close'].rolling(25, min_periods=1).mean()
    df['MA_100'] = df['Close'].rolling(100, min_periods=1).mean()
    df['Volatility'] = (df['High'] - df['Low']) / df['Open']

    last_peak_idx = 0
    df['Days_Since_Last_Peak'] = 0
    for i in range(1, len(df)):
        if df.loc[i, 'Close'] > df.loc[last_peak_idx, 'Close']:
            last_peak_idx = i
        df.loc[i, 'Days_Since_Last_Peak'] = (df.loc[i, 'Date'] - df.loc[last_peak_idx, 'Date']).days

    last_peak_price = df.loc[last_peak_idx, 'Close']
    df['Decline_Since_Last_Peak'] = (df['Close'] - last_peak_price) / last_peak_price
    df['One_Week_Growth'] = df['Close'].pct_change(periods=5)

    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = gain.rolling(14).mean() / loss.rolling(14).mean()
    df['RSI'] = 100 - 100 / (1 + rs)
    df['RSI'].fillna(50, inplace=True)

    df['Price_to_MA25'] = df['Close'] / df['MA_25']
    df['Price_to_MA100'] = df['Close'] / df['MA_100']

    feats = [
        'Close', 'Volatility', 'MA_25', 'MA_100',
        'Decline_Since_Last_Peak', 'Days_Since_Last_Peak',
        'One_Week_Growth', 'RSI', 'Price_to_MA25', 'Price_to_MA100'
    ]
    X = df[feats].fillna(0)

    df['Sell_Probability'] = sell_model.predict_proba(X)[:, 1]
    df['Sell_Signal'] = df['Sell_Probability'] > prob_threshold

    return df

ticker = "NVDA"
nvda_df = predict_sell_signal(
    ticker,
    start_date="2025-1-23",
    end_date="2025-04-28"
)

plt.figure(figsize=(15,8))
plt.plot(nvda_df['Date'], nvda_df['Close'], label='Close Price')
plt.scatter(
    nvda_df[nvda_df['Sell_Signal']]['Date'],
    nvda_df[nvda_df['Sell_Signal']]['Close'],
    c='green', s=100, label='Sell Signal', zorder=5
)
ax2 = plt.twinx()
ax2.fill_between(
    nvda_df['Date'], 0, nvda_df['Sell_Probability'],
    color='green', alpha=0.3, label='Sell Probability'
)
ax2.set_ylabel('Sell Probability')
ax2.set_ylim(0,1)

plt.title(f'{ticker} • Sell‑signal back‑test\n{nvda_df.Date.min().date()} → {nvda_df.Date.max().date()}')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

out_name = f"./Daniel's Code/{ticker}_sell_analysis_{nvda_df.Date.min().strftime('%Y%m%d')}_{nvda_df.Date.max().strftime('%Y%m%d')}.csv"
nvda_df.to_csv(out_name, index=False)
print(f"Range analysis saved to → {out_name}")