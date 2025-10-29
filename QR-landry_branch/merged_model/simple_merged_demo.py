#!/usr/bin/env python3
"""
Simplified demo of the merged trading model without XGBoost dependency
This shows the architecture and concepts without requiring the actual models
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

class SimpleMergedDemo:
    """
    Simplified demonstration of the merged trading model concept
    Uses mock predictions instead of actual XGBoost models
    """
    
    def __init__(self):
        self.buy_threshold = 0.75
        self.sell_threshold = 0.75
        self.cooldown_days = 3
        
    def fetch_sample_data(self, ticker="NVDA", days_back=60):
        """Fetch real stock data for demonstration"""
        print(f"📈 Fetching {ticker} data for the last {days_back} days...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        stock = yf.Ticker(ticker)
        df = stock.history(start=start_date, end=end_date).reset_index()
        df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
        
        print(f"✓ Fetched {len(df)} days of data")
        return df
    
    def compute_demo_features(self, df):
        """Compute basic technical indicators for demonstration"""
        print("🔧 Computing technical indicators...")
        
        # Basic indicators
        df['MA_25'] = df['Close'].rolling(window=25, min_periods=1).mean()
        df['MA_100'] = df['Close'].rolling(window=100, min_periods=1).mean()
        df['Volatility'] = (df['High'] - df['Low']) / df['Open']
        df['Daily_Return'] = df['Close'].pct_change()
        
        # RSI calculation
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        rs = avg_gain / avg_loss
        df['RSI'] = 100 - (100 / (1 + rs))
        df['RSI'].fillna(50, inplace=True)
        
        # Price ratios
        df['Price_to_MA25'] = df['Close'] / df['MA_25']
        df['Price_to_MA100'] = df['Close'] / df['MA_100']
        
        print("✓ Technical indicators computed")
        return df
    
    def generate_mock_predictions(self, df):
        """Generate mock buy/sell predictions for demonstration"""
        print("🤖 Generating mock predictions...")
        
        # Create realistic-looking mock probabilities
        np.random.seed(42)  # For reproducible results
        
        # Base probabilities that follow some market logic
        base_buy_prob = 0.3 + 0.2 * np.sin(np.arange(len(df)) * 0.1) + np.random.normal(0, 0.1, len(df))
        base_sell_prob = 0.3 + 0.2 * np.cos(np.arange(len(df)) * 0.1) + np.random.normal(0, 0.1, len(df))
        
        # Add some correlation with RSI
        rsi_factor = (50 - df['RSI']) / 50  # Higher RSI = lower buy prob
        base_buy_prob += rsi_factor * 0.2
        base_sell_prob += (-rsi_factor) * 0.2
        
        # Add volatility factor
        vol_factor = df['Volatility'] * 2
        base_buy_prob += vol_factor
        base_sell_prob += vol_factor
        
        # Ensure probabilities are between 0 and 1
        df['Buy_Probability'] = np.clip(base_buy_prob, 0, 1)
        df['Sell_Probability'] = np.clip(base_sell_prob, 0, 1)
        
        print("✓ Mock predictions generated")
        return df
    
    def resolve_signals(self, df):
        """Apply signal logic and conflict resolution"""
        print("⚡ Resolving signal conflicts...")
        
        df['Buy_Signal'] = df['Buy_Probability'] > self.buy_threshold
        df['Sell_Signal'] = df['Sell_Probability'] > self.sell_threshold
        df['Action'] = 'HOLD'
        df['Confidence'] = 0.0
        df['Signal_Strength'] = df['Buy_Probability'] - df['Sell_Probability']
        
        last_signal_date = None
        
        for i in range(len(df)):
            current_date = df.loc[i, 'Date']
            buy_signal = df.loc[i, 'Buy_Signal']
            sell_signal = df.loc[i, 'Sell_Signal']
            buy_prob = df.loc[i, 'Buy_Probability']
            sell_prob = df.loc[i, 'Sell_Probability']
            
            # Check cooldown period
            if last_signal_date is not None:
                days_since_last = (current_date - last_signal_date).days
                if days_since_last < self.cooldown_days:
                    continue
            
            # Priority rules: Sell signals override buy signals
            if sell_signal:
                df.loc[i, 'Action'] = 'SELL'
                df.loc[i, 'Confidence'] = sell_prob
                last_signal_date = current_date
            elif buy_signal:
                df.loc[i, 'Action'] = 'BUY'
                df.loc[i, 'Confidence'] = buy_prob
                last_signal_date = current_date
        
        print("✓ Signal conflicts resolved")
        return df
    
    def analyze_results(self, df):
        """Analyze the results and show statistics"""
        print("\n" + "="*60)
        print("📊 MERGED MODEL PERFORMANCE ANALYSIS")
        print("="*60)
        
        buy_signals = df[df['Buy_Signal']]
        sell_signals = df[df['Sell_Signal']]
        actions = df[df['Action'] != 'HOLD']
        
        print(f"📈 Total Buy Signals: {len(buy_signals)}")
        print(f"📉 Total Sell Signals: {len(sell_signals)}")
        print(f"🎯 Total Actions: {len(actions)}")
        
        if len(buy_signals) > 0:
            print(f"📊 Average Buy Confidence: {buy_signals['Confidence'].mean():.3f}")
        if len(sell_signals) > 0:
            print(f"📊 Average Sell Confidence: {sell_signals['Confidence'].mean():.3f}")
        
        # Show recent signals
        recent_signals = actions.tail(5)
        if not recent_signals.empty:
            print("\n🕒 RECENT SIGNALS:")
            for _, row in recent_signals.iterrows():
                print(f"   {row['Date'].date()}: {row['Action']} (Confidence: {row['Confidence']:.3f})")
        
        # Latest recommendation
        latest = df.iloc[-1]
        print(f"\n🎯 LATEST RECOMMENDATION:")
        print(f"   Date: {latest['Date'].date()}")
        print(f"   Close Price: ${latest['Close']:.2f}")
        print(f"   Buy Probability: {latest['Buy_Probability']:.3f}")
        print(f"   Sell Probability: {latest['Sell_Probability']:.3f}")
        print(f"   Recommended Action: {latest['Action']}")
        print(f"   Confidence: {latest['Confidence']:.3f}")
        
        return df
    
    def create_visualization(self, df):
        """Create a simple visualization"""
        print("\n📊 Creating visualization...")
        
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 12))
        
        # Price chart with signals
        ax1.plot(df['Date'], df['Close'], label='Close Price', color='blue', linewidth=2)
        
        # Buy signals
        buy_signals = df[df['Buy_Signal']]
        if not buy_signals.empty:
            ax1.scatter(buy_signals['Date'], buy_signals['Close'], 
                       color='green', marker='^', s=100, label='Buy Signal', zorder=5)
        
        # Sell signals
        sell_signals = df[df['Sell_Signal']]
        if not sell_signals.empty:
            ax1.scatter(sell_signals['Date'], sell_signals['Close'], 
                       color='red', marker='v', s=100, label='Sell Signal', zorder=5)
        
        ax1.set_title('Stock Price with Trading Signals', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Price ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Buy probability
        ax2.plot(df['Date'], df['Buy_Probability'], label='Buy Probability', color='green', linewidth=2)
        ax2.axhline(y=self.buy_threshold, color='green', linestyle='--', alpha=0.7, label='Buy Threshold')
        ax2.set_ylabel('Probability')
        ax2.set_title('Buy Signal Probability', fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Sell probability
        ax3.plot(df['Date'], df['Sell_Probability'], label='Sell Probability', color='red', linewidth=2)
        ax3.axhline(y=self.sell_threshold, color='red', linestyle='--', alpha=0.7, label='Sell Threshold')
        ax3.set_ylabel('Probability')
        ax3.set_xlabel('Date')
        ax3.set_title('Sell Signal Probability', fontsize=12)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print("✓ Visualization created")
    
    def save_results(self, df, filename="demo_results.csv"):
        """Save results to CSV"""
        output_cols = [
            'Date', 'Close', 'Buy_Probability', 'Sell_Probability', 
            'Buy_Signal', 'Sell_Signal', 'Action', 'Confidence', 'Signal_Strength'
        ]
        
        df_output = df[output_cols].copy()
        df_output.to_csv(filename, index=False)
        print(f"💾 Results saved to: {filename}")

def main():
    """Run the simplified merged model demo"""
    print("🎯 SIMPLIFIED MERGED TRADING MODEL DEMO")
    print("="*60)
    print("This demo shows the merged model concept using mock predictions")
    print("(The actual model requires XGBoost with OpenMP runtime)")
    print("="*60)
    
    # Initialize demo
    demo = SimpleMergedDemo()
    
    # Get user input
    ticker = input("Enter ticker symbol (default: NVDA): ").strip() or "NVDA"
    days_back = input("Enter days to analyze (default: 60): ").strip()
    days_back = int(days_back) if days_back.isdigit() else 60
    
    try:
        # Fetch data
        df = demo.fetch_sample_data(ticker, days_back)
        
        # Compute features
        df = demo.compute_demo_features(df)
        
        # Generate mock predictions
        df = demo.generate_mock_predictions(df)
        
        # Resolve signals
        df = demo.resolve_signals(df)
        
        # Analyze results
        df = demo.analyze_results(df)
        
        # Ask for visualization
        show_viz = input("\nShow visualization? (y/n): ").strip().lower()
        if show_viz in ['y', 'yes']:
            demo.create_visualization(df)
        
        # Ask for saving
        save_results = input("Save results to CSV? (y/n): ").strip().lower()
        if save_results in ['y', 'yes']:
            demo.save_results(df)
        
        print("\n🎉 DEMO COMPLETE!")
        print("\nThis demonstrates the merged model architecture:")
        print("• Combines buy and sell signal detection")
        print("• Resolves signal conflicts with priority rules")
        print("• Implements cooldown periods")
        print("• Provides confidence scoring")
        print("• Creates unified visualizations")
        
    except Exception as e:
        print(f"❌ Error during demo: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
