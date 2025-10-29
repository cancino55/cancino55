import glob, os
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt


ticker = "NVDA"                    
pattern = f"./Daniel's Code/{ticker}_sell_analysis_*.csv"
latest_path = max(glob.glob(pattern), key=os.path.getmtime)

print(f"Using file → {latest_path}")

df = pd.read_csv(latest_path)
df['Date'] = pd.to_datetime(df['Date'])

fig, ax1 = plt.subplots(figsize=(15, 8))


ax1.plot(df['Date'], df['Close'], label='Close Price', linewidth=1.6, zorder=1)
ax1.set_xlabel('Date')
ax1.set_ylabel('Price (USD)')
ax1.tick_params(axis='x', rotation=45)


sells = df[df['Sell_Signal']]
ax1.scatter(sells['Date'], sells['Close'],
            color='green', s=80, label='Sell Signal', zorder=5)

ax2 = ax1.twinx()
ax2.fill_between(df['Date'], 0, df['Sell_Probability'],
                 color='green', alpha=0.25, label='Sell Probability')
ax2.set_ylabel('Sell Probability')
ax2.set_ylim(0, 1)


fig.suptitle(f'{ticker} | Close Price, Sell Signals & Model Probability')
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')
fig.tight_layout()
plt.show()


num_signals = sells.shape[0]
total_days  = len(df)
latest      = df.iloc[-1]

print("\nSummary")
print("-" * 50)
print(f"File analysed       : {latest_path}")
print(f"Date range          : {df['Date'].min().date()} → {df['Date'].max().date()}")
print(f"Total trading days  : {total_days}")
print(f"Sell signals        : {num_signals} ({num_signals/total_days:.2%})")
print("-" * 50)
print(f"Latest day ({latest['Date'].date()})")
print(f"  • Close Price     : ${latest['Close']:.2f}")
print(f"  • Sell Probability: {latest['Sell_Probability']:.2f}")
print(f"  • Sell Signal     : {'YES' if latest['Sell_Signal'] else 'NO'}")