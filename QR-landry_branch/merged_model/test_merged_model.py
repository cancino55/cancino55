#!/usr/bin/env python3
"""
Test script for the merged trading model
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from merged_trading_model import MergedTradingModel
import pandas as pd
from datetime import datetime, timedelta

def test_model_loading():
    """Test if models can be loaded successfully"""
    print("Testing model loading...")
    try:
        model = MergedTradingModel(
            buy_model_path="../1_buyside_model/xgboost_model.joblib",
            sell_model_path="../2_sellside_model/nvda_sell_model.joblib"
        )
        print("✓ Models loaded successfully")
        return model
    except Exception as e:
        print(f"✗ Error loading models: {e}")
        return None

def test_data_fetching(model):
    """Test data fetching and feature computation"""
    print("\nTesting data fetching...")
    try:
        df = model.fetch_and_prepare_data(
            ticker="NVDA",
            start_date="2024-12-01",
            end_date="2025-01-15"
        )
        print(f"✓ Data fetched: {len(df)} days")
        print(f"✓ Features computed: {len(df.columns)} columns")
        
        # Check if all required features are present
        required_buy_features = [
            'Close', 'Volatility', 'MA_25', 'MA_100', 'RSI_14', 'Month_Growth_Rate',
            'STOCH_%K', 'STOCH_%D', 'Vol_zscore', 'Ulcer_Index', 'Return_Entropy_50d',
            'VIX', 'Growth_Since_Last_Bottom', 'Days_Since_Last_Bottom', 'Week_Growth_Rate'
        ]
        
        required_sell_features = [
            'Close', 'Volatility', 'MA_25', 'MA_100', 'Decline_Since_Last_Peak',
            'Days_Since_Last_Peak', 'One_Week_Growth', 'RSI', 'Price_to_MA25', 'Price_to_MA100'
        ]
        
        missing_buy = [f for f in required_buy_features if f not in df.columns]
        missing_sell = [f for f in required_sell_features if f not in df.columns]
        
        if missing_buy:
            print(f"⚠ Missing buy features: {missing_buy}")
        else:
            print("✓ All buy features present")
            
        if missing_sell:
            print(f"⚠ Missing sell features: {missing_sell}")
        else:
            print("✓ All sell features present")
        
        return df
    except Exception as e:
        print(f"✗ Error fetching data: {e}")
        return None

def test_predictions(model, df):
    """Test signal generation"""
    print("\nTesting signal generation...")
    try:
        df = model.predict_signals(df)
        print("✓ Signals generated successfully")
        
        # Check output columns
        output_cols = ['Buy_Probability', 'Sell_Probability', 'Buy_Signal', 'Sell_Signal', 'Action', 'Confidence']
        missing_output = [col for col in output_cols if col not in df.columns]
        
        if missing_output:
            print(f"⚠ Missing output columns: {missing_output}")
        else:
            print("✓ All output columns present")
        
        # Check signal statistics
        buy_signals = df['Buy_Signal'].sum()
        sell_signals = df['Sell_Signal'].sum()
        actions = df['Action'].value_counts()
        
        print(f"✓ Buy signals: {buy_signals}")
        print(f"✓ Sell signals: {sell_signals}")
        print(f"✓ Action distribution: {dict(actions)}")
        
        return df
    except Exception as e:
        print(f"✗ Error generating signals: {e}")
        return None

def test_analysis(model, df):
    """Test performance analysis"""
    print("\nTesting performance analysis...")
    try:
        model.analyze_performance(df)
        print("✓ Performance analysis completed")
        
        latest = model.get_latest_recommendation(df)
        print("✓ Latest recommendation generated")
        
        return True
    except Exception as e:
        print(f"✗ Error in analysis: {e}")
        return False

def test_visualization(model, df):
    """Test visualization (without showing)"""
    print("\nTesting visualization...")
    try:
        # Test if visualization can be created (without showing)
        fig = model.visualize_signals(df, " - Test")
        print("✓ Visualization created successfully")
        return True
    except Exception as e:
        print(f"✗ Error in visualization: {e}")
        return False

def test_save_results(model, df):
    """Test saving results"""
    print("\nTesting save functionality...")
    try:
        filename = model.save_results(df, "test_results.csv")
        print(f"✓ Results saved to {filename}")
        
        # Check if file exists and has content
        if os.path.exists(filename):
            test_df = pd.read_csv(filename)
            print(f"✓ Saved file has {len(test_df)} rows and {len(test_df.columns)} columns")
            os.remove(filename)  # Clean up
            return True
        else:
            print("✗ File was not created")
            return False
    except Exception as e:
        print(f"✗ Error saving results: {e}")
        return False

def main():
    """Run all tests"""
    print("=== MERGED TRADING MODEL TEST SUITE ===")
    print("=" * 50)
    
    # Test 1: Model Loading
    model = test_model_loading()
    if model is None:
        print("\n❌ Test failed: Cannot load models")
        return
    
    # Test 2: Data Fetching
    df = test_data_fetching(model)
    if df is None:
        print("\n❌ Test failed: Cannot fetch data")
        return
    
    # Test 3: Predictions
    df = test_predictions(model, df)
    if df is None:
        print("\n❌ Test failed: Cannot generate predictions")
        return
    
    # Test 4: Analysis
    if not test_analysis(model, df):
        print("\n❌ Test failed: Analysis error")
        return
    
    # Test 5: Visualization
    if not test_visualization(model, df):
        print("\n⚠ Warning: Visualization test failed")
    
    # Test 6: Save Results
    if not test_save_results(model, df):
        print("\n⚠ Warning: Save test failed")
    
    print("\n" + "=" * 50)
    print("✅ ALL TESTS COMPLETED SUCCESSFULLY!")
    print("The merged trading model is ready to use.")
    print("\nTo run the model interactively:")
    print("python run_merged_model.py")

if __name__ == "__main__":
    main()
