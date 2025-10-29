import pandas as pd
import numpy as np
import joblib
import yfinance as yf
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from ta import momentum, volume, volatility
from scipy.stats import entropy
import warnings
warnings.filterwarnings('ignore')

class MergedTradingModel:
    """
    Unified interface for both buyside (dip detection) and sellside (peak detection) models.
    Combines all features and provides comprehensive trading signals.
    """
    
    def __init__(self, buy_model_path, sell_model_path):
        self.buy_model = joblib.load(buy_model_path)
        self.sell_model = joblib.load(sell_model_path)
        self.buy_threshold = 0.75
        self.sell_threshold = 0.75
        self.cooldown_days = 3  # Minimum days between signals
        
    def fetch_and_prepare_data(self, ticker="NVDA", start_date=None, end_date=None, days_back=120):
        """Fetch stock data and compute all features for both models"""
        if end_date is None:
            end_date = datetime.now()
        else:
            end_date = pd.to_datetime(end_date)
        if start_date is None:
            start_date = end_date - timedelta(days=days_back)
        else:
            start_date = pd.to_datetime(start_date)
            
        # Fetch stock data
        stock = yf.Ticker(ticker)
        df = stock.history(start=start_date, end=end_date).reset_index()
        df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
        
        # Add today's data if available
        today_data = stock.history(period="1d").reset_index()
        if not today_data.empty:
            today_data['Date'] = pd.to_datetime(today_data['Date']).dt.tz_localize(None)
            today_data = today_data[['Date', 'Close', 'High', 'Low', 'Open', 'Volume']]
            df = pd.concat([df, today_data], ignore_index=True)
        
        # Compute all features from both models
        df = self._compute_buyside_features(df)
        df = self._compute_sellside_features(df)
        df = self._compute_combined_features(df)
        
        return df
    
    def _compute_buyside_features(self, df):
        """Compute features for buyside model (dip detection)"""
        # Base features
        df['Daily_Return'] = df['Close'].pct_change()
        df['Volatility'] = (df['High'] - df['Low']) / df['Open']
        df['MA_25'] = df['Close'].rolling(window=25, min_periods=1).mean()
        df['MA_100'] = df['Close'].rolling(window=100, min_periods=1).mean()
        df['RSI_14'] = momentum.RSIIndicator(close=df['Close'], window=14).rsi()
        
        # Growth rate calculations
        def compute_growth_rate(i, closes):
            if i < 12:
                return (closes[i] - closes[0]) / closes[0]
            else:
                return (closes[i] - closes[i - 12]) / closes[i - 12]
        
        df['Month_Growth_Rate'] = df['Close'].rolling(window=len(df), min_periods=1).apply(
            lambda x: compute_growth_rate(len(x)-1, x.values), raw=False
        )
        
        # Stochastic indicators
        low50 = df['Low'].rolling(window=50, min_periods=1).min()
        high50 = df['High'].rolling(window=50, min_periods=1).max()
        df['STOCH_%K'] = (df['Close'] - low50) / (high50 - low50) * 100
        df['STOCH_%D'] = df['STOCH_%K'].rolling(window=20, min_periods=1).mean()
        
        # Volatility z-score
        df['Roll_Vol_20d'] = df['Daily_Return'].rolling(window=20, min_periods=1).std()
        vol_mean = df['Roll_Vol_20d'].rolling(window=126, min_periods=1).mean()
        vol_std = df['Roll_Vol_20d'].rolling(window=126, min_periods=1).std()
        df['Vol_zscore'] = (df['Roll_Vol_20d'] - vol_mean) / vol_std
        
        # Ulcer Index
        ui = []
        for i in range(len(df)):
            window = df['Close'].iloc[max(0, i-13) : i+1]
            peak = window.max()
            dd = (peak - window) / peak
            ui.append(np.sqrt((dd**2).mean()))
        df['Ulcer_Index'] = ui
        
        # Return entropy
        def calc_entropy(series):
            arr = series[~np.isnan(series)]
            if arr.size == 0:
                return 0.0
            counts, _ = np.histogram(arr, bins=10)
            return entropy(counts + 1)
        
        df['Return_Entropy_50d'] = (
            df['Daily_Return']
            .rolling(window=50, min_periods=1)
            .apply(calc_entropy, raw=False)
        )
        
        # VIX data
        try:
            vix = yf.Ticker("^VIX").history(start=df['Date'].min(), end=df['Date'].max()).reset_index()
            vix['Date'] = pd.to_datetime(vix['Date']).dt.tz_localize(None)
            vix = vix[['Date','Close']].rename(columns={'Close':'VIX'})
            df = df.merge(vix, on='Date', how='left')
        except:
            df['VIX'] = 20  # Default VIX value
        
        # Growth since last bottom
        df['Growth_Since_Last_Bottom'] = 0.0
        df['Days_Since_Last_Bottom'] = 0
        last_bot = 0
        for i in range(1, len(df)):
            if df.loc[i, 'Close'] < df.loc[last_bot, 'Close']:
                last_bot = i
            df.loc[i, 'Growth_Since_Last_Bottom'] = (
                df.loc[i, 'Close'] - df.loc[last_bot, 'Close']
            ) / df.loc[last_bot, 'Close']
            df.loc[i, 'Days_Since_Last_Bottom'] = i - last_bot
        
        # Week growth rate
        def compute_week_growth_rate(i, closes):
            if i < 5:
                return (closes[i] - closes[0]) / closes[0]
            else:
                return (closes[i] - closes[i - 5]) / closes[i - 5]
        
        df['Week_Growth_Rate'] = df['Close'].rolling(window=len(df), min_periods=1).apply(
            lambda x: compute_week_growth_rate(len(x)-1, x.values), raw=False
        )
        
        return df
    
    def _compute_sellside_features(self, df):
        """Compute features for sellside model (peak detection)"""
        # Days since last peak
        last_peak_index = 0
        df['Days_Since_Last_Peak'] = 0
        for i in range(1, len(df)):
            if df.loc[i, 'Close'] > df.loc[last_peak_index, 'Close']:
                last_peak_index = i
            df.loc[i, 'Days_Since_Last_Peak'] = (df.loc[i, 'Date'] - df.loc[last_peak_index, 'Date']).days
        
        # Decline since last peak
        last_peak_price = df.loc[last_peak_index, 'Close']
        df['Decline_Since_Last_Peak'] = (df['Close'] - last_peak_price) / last_peak_price
        
        # One week growth
        df['One_Week_Growth'] = df['Close'].pct_change(periods=5)
        
        # RSI (14-day)
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        rs = avg_gain / avg_loss
        df['RSI'] = 100 - (100 / (1 + rs))
        df['RSI'].fillna(50, inplace=True)
        
        # Price to MA ratios
        df['Price_to_MA25'] = df['Close'] / df['MA_25']
        df['Price_to_MA100'] = df['Close'] / df['MA_100']
        
        return df
    
    def _compute_combined_features(self, df):
        """Compute new features that combine both models"""
        # Days since last signal (either buy or sell)
        df['Days_Since_Last_Signal'] = 0
        df['Last_Signal_Type'] = 'None'
        
        # Signal strength (difference between buy and sell probabilities)
        df['Signal_Strength'] = 0.0
        
        # Market regime indicator
        df['Market_Regime'] = 'Neutral'  # Bull, Bear, Neutral
        
        return df
    
    def predict_signals(self, df):
        """Generate predictions from both models"""
        # Prepare features for buyside model
        buy_features = [
            'Close', 'Volatility', 'MA_25', 'MA_100', 'RSI_14', 'Month_Growth_Rate',
            'STOCH_%K', 'STOCH_%D', 'Vol_zscore', 'Ulcer_Index', 'Return_Entropy_50d',
            'VIX', 'Growth_Since_Last_Bottom', 'Days_Since_Last_Bottom', 'Week_Growth_Rate'
        ]
        
        # Prepare features for sellside model
        sell_features = [
            'Close', 'Volatility', 'MA_25', 'MA_100', 'Decline_Since_Last_Peak',
            'Days_Since_Last_Peak', 'One_Week_Growth', 'RSI', 'Price_to_MA25', 'Price_to_MA100'
        ]
        
        # Fill missing values
        df = df.fillna(0)
        
        # Get predictions
        X_buy = df[buy_features]
        X_sell = df[sell_features]
        
        df['Buy_Probability'] = self.buy_model.predict_proba(X_buy)[:, 1]
        df['Sell_Probability'] = self.sell_model.predict_proba(X_sell)[:, 1]
        
        # Generate signals with conflict resolution
        df = self._resolve_signal_conflicts(df)
        
        return df
    
    def _resolve_signal_conflicts(self, df):
        """Handle conflicting signals with priority rules and cooldown periods"""
        df['Buy_Signal'] = False
        df['Sell_Signal'] = False
        df['Action'] = 'HOLD'
        df['Confidence'] = 0.0
        df['Signal_Strength'] = df['Buy_Probability'] - df['Sell_Probability']
        
        last_signal_date = None
        
        for i in range(len(df)):
            current_date = df.loc[i, 'Date']
            buy_prob = df.loc[i, 'Buy_Probability']
            sell_prob = df.loc[i, 'Sell_Probability']
            
            # Check cooldown period
            if last_signal_date is not None:
                days_since_last = (current_date - last_signal_date).days
                if days_since_last < self.cooldown_days:
                    continue
            
            # Priority rules: Sell signals override buy signals
            if sell_prob > self.sell_threshold:
                df.loc[i, 'Sell_Signal'] = True
                df.loc[i, 'Action'] = 'SELL'
                df.loc[i, 'Confidence'] = sell_prob
                last_signal_date = current_date
            elif buy_prob > self.buy_threshold:
                df.loc[i, 'Buy_Signal'] = True
                df.loc[i, 'Action'] = 'BUY'
                df.loc[i, 'Confidence'] = buy_prob
                last_signal_date = current_date
        
        return df
    
    def analyze_performance(self, df):
        """Analyze model performance and generate insights"""
        buy_signals = df[df['Buy_Signal']]
        sell_signals = df[df['Sell_Signal']]
        
        print("=== MERGED MODEL PERFORMANCE ANALYSIS ===")
        print(f"Total Buy Signals: {len(buy_signals)}")
        print(f"Total Sell Signals: {len(sell_signals)}")
        print(f"Average Buy Confidence: {buy_signals['Confidence'].mean():.3f}")
        print(f"Average Sell Confidence: {sell_signals['Confidence'].mean():.3f}")
        
        # Recent signals
        recent_signals = df[df['Action'] != 'HOLD'].tail(5)
        if not recent_signals.empty:
            print("\n=== RECENT SIGNALS ===")
            for _, row in recent_signals.iterrows():
                print(f"{row['Date'].date()}: {row['Action']} (Confidence: {row['Confidence']:.3f})")
        
        return df
    
    def visualize_signals(self, df, title_suffix=""):
        """Create comprehensive visualization of both buy and sell signals"""
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('Price with Trading Signals', 'Buy Probability', 'Sell Probability'),
            vertical_spacing=0.08,
            row_heights=[0.5, 0.25, 0.25]
        )
        
        # Main price chart with signals
        fig.add_trace(
            go.Scatter(x=df['Date'], y=df['Close'], mode='lines', name='Close Price', line=dict(color='blue')),
            row=1, col=1
        )
        
        # Buy signals
        buy_signals = df[df['Buy_Signal']]
        if not buy_signals.empty:
            fig.add_trace(
                go.Scatter(
                    x=buy_signals['Date'], y=buy_signals['Close'],
                    mode='markers', name='Buy Signal', marker=dict(color='green', size=10, symbol='triangle-up'),
                    text=[f"Conf: {c:.2f}" for c in buy_signals['Confidence']],
                    hovertemplate="Date: %{x}<br>Price: %{y:.2f}<br>Confidence: %{text}<extra></extra>"
                ),
                row=1, col=1
            )
        
        # Sell signals
        sell_signals = df[df['Sell_Signal']]
        if not sell_signals.empty:
            fig.add_trace(
                go.Scatter(
                    x=sell_signals['Date'], y=sell_signals['Close'],
                    mode='markers', name='Sell Signal', marker=dict(color='red', size=10, symbol='triangle-down'),
                    text=[f"Conf: {c:.2f}" for c in sell_signals['Confidence']],
                    hovertemplate="Date: %{x}<br>Price: %{y:.2f}<br>Confidence: %{text}<extra></extra>"
                ),
                row=1, col=1
            )
        
        # Buy probability
        fig.add_trace(
            go.Scatter(x=df['Date'], y=df['Buy_Probability'], mode='lines', name='Buy Probability', line=dict(color='green')),
            row=2, col=1
        )
        fig.add_hline(y=self.buy_threshold, line_dash="dash", line_color="green", row=2, col=1)
        
        # Sell probability
        fig.add_trace(
            go.Scatter(x=df['Date'], y=df['Sell_Probability'], mode='lines', name='Sell Probability', line=dict(color='red')),
            row=3, col=1
        )
        fig.add_hline(y=self.sell_threshold, line_dash="dash", line_color="red", row=3, col=1)
        
        # Update layout
        fig.update_layout(
            title=f'Merged Trading Model Analysis{title_suffix}',
            height=800,
            showlegend=True
        )
        
        fig.update_xaxes(title_text="Date", row=3, col=1)
        fig.update_yaxes(title_text="Price", row=1, col=1)
        fig.update_yaxes(title_text="Probability", row=2, col=1)
        fig.update_yaxes(title_text="Probability", row=3, col=1)
        
        fig.show()
        return fig
    
    def get_latest_recommendation(self, df):
        """Get the latest trading recommendation"""
        latest = df.iloc[-1]
        
        print("=== LATEST TRADING RECOMMENDATION ===")
        print(f"Date: {latest['Date'].date()}")
        print(f"Close Price: ${latest['Close']:.2f}")
        print(f"Buy Probability: {latest['Buy_Probability']:.3f}")
        print(f"Sell Probability: {latest['Sell_Probability']:.3f}")
        print(f"Recommended Action: {latest['Action']}")
        print(f"Confidence: {latest['Confidence']:.3f}")
        
        if latest['Action'] != 'HOLD':
            print(f"Signal Strength: {latest['Signal_Strength']:.3f}")
        
        return latest
    
    def save_results(self, df, filename=None):
        """Save results to CSV"""
        if filename is None:
            filename = f"merged_trading_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        # Select relevant columns for output
        output_cols = [
            'Date', 'Close', 'Buy_Probability', 'Sell_Probability', 'Buy_Signal', 'Sell_Signal',
            'Action', 'Confidence', 'Signal_Strength'
        ]
        
        df_output = df[output_cols].copy()
        df_output.to_csv(filename, index=False)
        print(f"Results saved to: {filename}")
        return filename

# Example usage
if __name__ == "__main__":
    # Initialize the merged model
    merged_model = MergedTradingModel(
        buy_model_path="../1_buyside_model/xgboost_model.joblib",
        sell_model_path="../2_sellside_model/nvda_sell_model.joblib"
    )
    
    # Fetch and prepare data
    df = merged_model.fetch_and_prepare_data(
        ticker="NVDA",
        start_date="2024-01-01",
        end_date="2025-01-15"
    )
    
    # Generate predictions
    df = merged_model.predict_signals(df)
    
    # Analyze performance
    df = merged_model.analyze_performance(df)
    
    # Get latest recommendation
    merged_model.get_latest_recommendation(df)
    
    # Visualize results
    merged_model.visualize_signals(df, " - NVDA Analysis")
    
    # Save results
    merged_model.save_results(df)
