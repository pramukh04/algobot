import os
import pandas as pd
import ta
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

def calculate_rolling_zscore(series, window=252):
    """Calculates rolling z-score to normalize feature values dynamically."""
    rolling_mean = series.rolling(window=window, min_periods=1).mean()
    rolling_std = series.rolling(window=window, min_periods=1).std()
    
    # Avoid division by zero
    rolling_std = rolling_std.replace(0, np.nan)
    return (series - rolling_mean) / rolling_std

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    price_path = os.path.join(base_dir, '..', 'data', 'raw', 'sensex_ohlcv.csv')
    sentiment_path = os.path.join(base_dir, '..', 'data', 'processed', 'daily_sentiment.csv')
    output_dir = os.path.join(base_dir, '..', 'data', 'processed')
    os.makedirs(output_dir, exist_ok=True)

    logging.info("Loading Raw Price Data...")
    df = pd.read_csv(price_path)
    
    # Ensure proper datetime index for pandas-ta
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    df.sort_index(inplace=True)

    # 1. Feature Generation using 'ta'
    logging.info("Calculating Technical Indicators...")
    
    # RSI (14)
    df['RSI_14'] = ta.momentum.RSIIndicator(close=df['Close'], window=14).rsi()
    
    # MACD (12, 26, 9)
    macd = ta.trend.MACD(close=df['Close'], window_slow=26, window_fast=12, window_sign=9)
    df['MACD_12_26_9'] = macd.macd()
    df['MACDh_12_26_9'] = macd.macd_diff()
    df['MACDs_12_26_9'] = macd.macd_signal()
    
    # Bollinger Bands (20, std=2)
    bb = ta.volatility.BollingerBands(close=df['Close'], window=20, window_dev=2)
    df['BBL_20_2.0'] = bb.bollinger_lband()
    df['BBM_20_2.0'] = bb.bollinger_mavg()
    df['BBU_20_2.0'] = bb.bollinger_hband()
    
    # ATR (14)
    df['ATRr_14'] = ta.volatility.AverageTrueRange(high=df['High'], low=df['Low'], close=df['Close'], window=14).average_true_range()
    
    # SMA (50 & 200) - Kept for Macro Trend Accuracy
    df['SMA_50'] = ta.trend.SMAIndicator(close=df['Close'], window=50).sma_indicator()
    df['SMA_200'] = ta.trend.SMAIndicator(close=df['Close'], window=200).sma_indicator()
    
    # NEW MICRO-INDICATORS: High Sensitivity Momentum triggers for Rapid Scalp/Short execution
    df['RSI_3'] = ta.momentum.RSIIndicator(close=df['Close'], window=3).rsi()
    df['EMA_5'] = ta.trend.EMAIndicator(close=df['Close'], window=5).ema_indicator()
    df['EMA_9'] = ta.trend.EMAIndicator(close=df['Close'], window=9).ema_indicator()
    
    # VWAP (Daily Reset)
    # Note: On a daily OHLC dataset, a strictly "daily reset" VWAP is mathematically 
    # identical to the day's Typical Price: (High + Low + Close) / 3. 
    # We create it explicitly as the typical price to serve as the daily VWAP proxy.
    df['VWAP_Daily'] = (df['High'] + df['Low'] + df['Close']) / 3.0

    # 2. Predictive Target & Leakage Prevention (SHIFT)
    # The agent makes decisions at the end of Day T using data from Day T. 
    # The actual reward/target is what happens on Day T+1.
    df['Next_Day_Close'] = df['Close'].shift(-1)
    df['Target_Return'] = (df['Next_Day_Close'] - df['Close']) / df['Close']
    
    # Clean up purely predictive internal tracker
    df.drop(columns=['Next_Day_Close'], inplace=True)

    # 3. Rolling Z-Score Normalization
    # We apply a roughly 1-year (252 trading days) rolling window to normalize features.
    logging.info("Applying Rolling Z-Score Normalization...")
    indicator_cols = [col for col in df.columns if col not in ['Open', 'High', 'Low', 'Close', 'Volume', 'Target_Return']]
    
    for col in indicator_cols:
        # Normalize the indicator values so they are stable over time for RL
        df[f"{col}_zscore"] = calculate_rolling_zscore(df[col], window=252)

    df.reset_index(inplace=True)
    df['Date'] = df['Date'].dt.date

    # 4. Merge with Sentiment
    # We use Left merge because we want all trading dates, even if sentiment is missing.
    logging.info("Merging with Sentiment Data...")
    if os.path.exists(sentiment_path):
        sentiment_df = pd.read_csv(sentiment_path)
        sentiment_df['Date'] = pd.to_datetime(sentiment_df['Date']).dt.date
        
        # Merge on Date. Drop Ticker if present since we aggregated to master
        if 'Ticker' in sentiment_df.columns:
            sentiment_df.drop(columns=['Ticker'], inplace=True)
            
        df = pd.merge(df, sentiment_df, on='Date', how='left')
        df['Sentiment'] = df['Sentiment'].fillna(0.0) # Fill days with no sentiment
    else:
        logging.warning("Sentiment data not found. Setting Sentiment to 0.0")
        df['Sentiment'] = 0.0

    # 5. Drop NaN rows (Will drop the first 200 rows due to SMA_200)
    logging.info(f"Row count before dropping NaNs: {len(df)}")
    df.dropna(inplace=True)
    logging.info(f"Row count after dropping NaNs (Master Dataset ready): {len(df)}")

    # Save to master CSV
    master_path = os.path.join(output_dir, 'master_dataset.csv')
    df.to_csv(master_path, index=False)
    logging.info(f"Master Dataset seamlessly saved to {os.path.normpath(master_path)}")

if __name__ == "__main__":
    main()
