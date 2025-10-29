#!/usr/bin/env python3
"""
Simple script to run the merged trading model
"""

from merged_trading_model import MergedTradingModel
import pandas as pd
from datetime import datetime

def main():
    print("=== MERGED TRADING MODEL ===")
    print("Combining Buyside (Dip Detection) and Sellside (Peak Detection) Models")
    print("=" * 60)
    
    # Initialize the merged model
    try:
        merged_model = MergedTradingModel(
            buy_model_path="../1_buyside_model/xgboost_model.joblib",
            sell_model_path="../2_sellside_model/nvda_sell_model.joblib"
        )
        print("✓ Models loaded successfully")
    except Exception as e:
        print(f"✗ Error loading models: {e}")
        return
    
    # Get user input for analysis
    ticker = input("Enter ticker symbol (default: NVDA): ").strip() or "NVDA"
    days_back = input("Enter days to analyze (default: 120): ").strip()
    days_back = int(days_back) if days_back.isdigit() else 120
    
    print(f"\nAnalyzing {ticker} for the last {days_back} days...")
    
    try:
        # Fetch and prepare data
        df = merged_model.fetch_and_prepare_data(
            ticker=ticker,
            days_back=days_back
        )
        print(f"✓ Data fetched: {len(df)} days")
        
        # Generate predictions
        df = merged_model.predict_signals(df)
        print("✓ Predictions generated")
        
        # Analyze performance
        df = merged_model.analyze_performance(df)
        
        # Get latest recommendation
        merged_model.get_latest_recommendation(df)
        
        # Ask user if they want to visualize
        show_viz = input("\nShow visualization? (y/n): ").strip().lower()
        if show_viz in ['y', 'yes']:
            merged_model.visualize_signals(df, f" - {ticker} Analysis")
        
        # Ask user if they want to save results
        save_results = input("Save results to CSV? (y/n): ").strip().lower()
        if save_results in ['y', 'yes']:
            filename = merged_model.save_results(df)
            print(f"✓ Results saved to {filename}")
        
        print("\n=== ANALYSIS COMPLETE ===")
        
    except Exception as e:
        print(f"✗ Error during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
