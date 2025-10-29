# Merged Trading Model

A unified interface that combines both buyside (dip detection) and sellside (peak detection) models to provide comprehensive trading signals.

## Features

### 🎯 **Dual Model Architecture**
- **Buyside Model**: Detects low points (dips) for buying opportunities
- **Sellside Model**: Detects high points (peaks) for selling opportunities
- **Unified Interface**: Single interface to run both models simultaneously

### 📊 **Comprehensive Feature Set**
- **27 Total Features**: Combines all features from both models
- **Technical Indicators**: RSI, Stochastic, Moving Averages, Volatility
- **Market Sentiment**: VIX, Growth Rates, Entropy
- **Combined Features**: Days since last signal, signal strength

### 🚦 **Smart Signal Logic**
- **Conflict Resolution**: Sell signals override buy signals
- **Cooldown Period**: 3-day minimum between signals (configurable)
- **Confidence Scoring**: Probability-based confidence for each signal
- **Priority Rules**: Prevents conflicting simultaneous signals

### 📈 **Advanced Visualization**
- **Interactive Charts**: Plotly-based visualizations
- **Multi-panel Display**: Price, buy probability, sell probability
- **Signal Markers**: Clear buy/sell signal indicators
- **Hover Information**: Detailed signal information on hover

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Model
```bash
python run_merged_model.py
```

### 3. Programmatic Usage
```python
from merged_trading_model import MergedTradingModel

# Initialize the model
model = MergedTradingModel(
    buy_model_path="path/to/buy_model.joblib",
    sell_model_path="path/to/sell_model.joblib"
)

# Fetch data and generate predictions
df = model.fetch_and_prepare_data(ticker="NVDA", days_back=120)
df = model.predict_signals(df)

# Analyze and visualize
model.analyze_performance(df)
model.visualize_signals(df)
model.get_latest_recommendation(df)
```

## Model Architecture

### Input Features (27 total)

**Buyside Features (17):**
- Close, Volatility, MA_25, MA_100, RSI_14
- Month_Growth_Rate, STOCH_%K, STOCH_%D
- Vol_zscore, Ulcer_Index, Return_Entropy_50d
- VIX, Growth_Since_Last_Bottom, Days_Since_Last_Bottom
- Week_Growth_Rate

**Sellside Features (10):**
- Close, Volatility, MA_25, MA_100
- Decline_Since_Last_Peak, Days_Since_Last_Peak
- One_Week_Growth, RSI, Price_to_MA25, Price_to_MA100

### Output Format

**Signal Columns:**
- `Buy_Probability`: Probability of buy signal (0-1)
- `Sell_Probability`: Probability of sell signal (0-1)
- `Buy_Signal`: Boolean buy signal (threshold: 0.75)
- `Sell_Signal`: Boolean sell signal (threshold: 0.75)
- `Action`: Final recommendation (BUY/SELL/HOLD)
- `Confidence`: Confidence score for the action
- `Signal_Strength`: Difference between buy and sell probabilities

## Signal Logic

### Conflict Resolution
1. **Priority**: Sell signals override buy signals
2. **Cooldown**: 3-day minimum between any signals
3. **Thresholds**: Both models use 0.75 probability threshold
4. **Confidence**: Based on the probability of the chosen action

### Example Scenarios
- **Day 1**: Buy signal (0.80) → Action: BUY
- **Day 2**: Both signals (Buy: 0.85, Sell: 0.90) → Action: SELL (sell overrides)
- **Day 3**: Buy signal (0.80) → Action: HOLD (cooldown period)
- **Day 6**: Buy signal (0.80) → Action: BUY (cooldown expired)

## Configuration

### Model Parameters
```python
model = MergedTradingModel(
    buy_model_path="path/to/buy_model.joblib",
    sell_model_path="path/to/sell_model.joblib"
)

# Configurable parameters
model.buy_threshold = 0.75      # Buy signal threshold
model.sell_threshold = 0.75     # Sell signal threshold
model.cooldown_days = 3        # Days between signals
```

### Data Parameters
```python
df = model.fetch_and_prepare_data(
    ticker="NVDA",              # Stock symbol
    start_date="2024-01-01",   # Start date
    end_date="2025-01-15",     # End date
    days_back=120              # Days to analyze
)
```

## Output Files

### CSV Output
The model saves results with the following columns:
- Date, Close, Buy_Probability, Sell_Probability
- Buy_Signal, Sell_Signal, Action, Confidence, Signal_Strength

### Visualization
- Interactive Plotly charts
- Multi-panel display
- Hover information
- Signal markers

## Performance Metrics

The model provides comprehensive performance analysis:
- Total buy/sell signals generated
- Average confidence scores
- Recent signal history
- Signal distribution over time

## Requirements

- Python 3.8+
- pandas, numpy, yfinance
- matplotlib, plotly
- scikit-learn, xgboost
- ta (technical analysis library)

## File Structure

```
merged_model/
├── merged_trading_model.py    # Main model class
├── run_merged_model.py        # Simple runner script
├── requirements.txt           # Dependencies
└── README.md                  # This file
```

## Example Output

```
=== MERGED MODEL PERFORMANCE ANALYSIS ===
Total Buy Signals: 12
Total Sell Signals: 8
Average Buy Confidence: 0.823
Average Sell Confidence: 0.791

=== RECENT SIGNALS ===
2025-01-10: BUY (Confidence: 0.856)
2025-01-07: SELL (Confidence: 0.823)
2025-01-03: BUY (Confidence: 0.789)

=== LATEST TRADING RECOMMENDATION ===
Date: 2025-01-15
Close Price: $145.67
Buy Probability: 0.234
Sell Probability: 0.156
Recommended Action: HOLD
Confidence: 0.000
```

## Troubleshooting

### Common Issues
1. **Model Loading Error**: Ensure model files exist and are accessible
2. **Data Fetching Error**: Check internet connection and ticker symbol
3. **Feature Mismatch**: Ensure both models were trained with compatible features
4. **Memory Issues**: Reduce `days_back` parameter for large datasets

### Debug Mode
Enable debug output by setting environment variable:
```bash
export DEBUG=1
python run_merged_model.py
```
