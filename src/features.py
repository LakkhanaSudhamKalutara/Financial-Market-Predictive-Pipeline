"""Feature Engineering and Temporal Dataset Splitting Module.

This module encapsulates all feature engineering, technical indicator calculation, 
target variable derivation, and time-series chronological data splitting. It is
structured to prevent data leakage and look-ahead bias during model training.
"""

import pandas as pd
import numpy as np


def build_features(df, price_lags=5, volume_lags=5):
    """Engineers technical indicators and defines the forward-looking target variable.

    Calculates:
      1. Target Variable: The 5-day forward-looking moving average of close prices:
         y_t = (1 / 5) * sum_{i=1}^{5} Close_{t+i}
         This is computed by taking a rolling average of Close with a window of 5,
         and shifting it backward by 5 days (shift(-5)). Thus, y_t represents the
         average closing price over the subsequent 5 trading days relative to time t.
      2. Price Lags: Lags of the daily closing price (t-1, t-2, ..., t-n).
      3. Volume Lags: Lags of daily transaction volumes (t-1, t-2, ..., t-n).
      4. Moving Averages: Rolling averages of price over 5, 10, and 20 days.
      5. Historical Volatility: Rolling standard deviation of price over 5 and 10 days.
      6. Volume Averages: Rolling averages of trading volume over 5 and 10 days.
      7. High-Low Spread: Daily trading price range (High - Low) and its lag.

    Args:
        df (pd.DataFrame): The preprocessed DataFrame returned by ingestion.
        price_lags (int): The number of prior day closing price lags to compute.
            Defaults to 5.
        volume_lags (int): The number of prior day volume lags to compute.
            Defaults to 5.

    Returns:
        pd.DataFrame: A DataFrame with the engineered features, with the first
            20 rows dropped due to warm-up windows for the rolling features.
    """
    df = df.copy()
    
    # Cast base pricing columns to float for accurate technical indicator math
    df["close"] = df["close"].astype(float)
    df["volume"] = df["volume"].astype(float)
    
    # ----------------- 1. TARGET ENGINEERING -----------------
    # y_t is the future average close over trading days [t+1, t+2, t+3, t+4, t+5].
    # df['close'].rolling(5).mean() computes average of [t-4, t-3, t-2, t-1, t].
    # Shifting by -5 moves future average back to index t.
    df["target"] = df["close"].rolling(window=5).mean().shift(-5)
    
    # ----------------- 2. PRICE LAG FEATURES -----------------
    # Shift prices forward to represent past trading data known at day t.
    for i in range(1, price_lags + 1):
        df[f"close_lag_{i}"] = df["close"].shift(i)
        
    # ----------------- 3. VOLUME LAG FEATURES -----------------
    # Shift volume indicators forward.
    for i in range(1, volume_lags + 1):
        df[f"volume_lag_{i}"] = df["volume"].shift(i)
        
    # ----------------- 4. MOVING AVERAGES (SMAs) -----------------
    # Traditional price moving averages representing standard trading intervals.
    df["sma_5"] = df["close"].rolling(window=5).mean()
    df["sma_10"] = df["close"].rolling(window=10).mean()
    df["sma_20"] = df["close"].rolling(window=20).mean()
    
    # ----------------- 5. HISTORICAL VOLATILITY -----------------
    # Measure price volatility via rolling standard deviation of daily levels.
    df["volatility_5"] = df["close"].rolling(window=5).std()
    df["volatility_10"] = df["close"].rolling(window=10).std()
    
    # ----------------- 6. VOLUME MOVING AVERAGES -----------------
    # Standard volume moving averages to monitor liquidity dynamics.
    df["volume_sma_5"] = df["volume"].rolling(window=5).mean()
    df["volume_sma_10"] = df["volume"].rolling(window=10).mean()
    
    # ----------------- 7. PRICE SPREADS -----------------
    # Daily price spread represents day volatility.
    if "high" in df.columns and "low" in df.columns:
        df["high_low_spread"] = df["high"] - df["low"]
        df["spread_lag_1"] = df["high_low_spread"].shift(1)
        
    # Drop rows at the beginning that do not have enough historical context.
    # The largest rolling window is 20 days (for sma_20), so we drop the first 20 rows.
    df = df.iloc[20:].copy()
    
    return df


def split_chronological(df, feature_cols, test_ratio=0.2):
    """Splits time-series data chronologically to prevent temporal data leakage.

    Splits the dataset as follows:
      1. Isolates a "prediction set" (X_predict) containing the latest 5 rows.
         These rows do not have target values because their 5-day forward average
         extends into the future.
      2. The remaining historical rows (where the target is present) are split
         chronologically based on the `test_ratio`. For example, if test_ratio=0.2,
         the first 80% is the training split, and the subsequent 20% is the test split.

    Args:
        df (pd.DataFrame): The DataFrame with engineered features and target.
        feature_cols (list): List of column names to extract as features (X).
        test_ratio (float): The proportion of the historical data to allocate
            for testing. Defaults to 0.2.

    Returns:
        dict: A dictionary containing:
            - 'X_train' (pd.DataFrame): Training features.
            - 'y_train' (pd.Series): Training target.
            - 'X_test' (pd.DataFrame): Testing features.
            - 'y_test' (pd.Series): Testing target.
            - 'X_predict' (pd.DataFrame): Features for the future forecasting window.
            - 'train_dates' (pd.Series): Dates for the training records.
            - 'test_dates' (pd.Series): Dates for the testing records.
            - 'predict_dates' (pd.Series): Dates for the forecasting window.
    """
    # 1. Separate the out-of-sample forecasting window (where target is NaN)
    predict_mask = df["target"].isna()
    predict_set = df[predict_mask].copy()
    
    # 2. Filter dataset for active model training and validation (where target is present)
    model_df = df[~predict_mask].copy()
    
    # Calculate chronological boundary indices
    n_rows = len(model_df)
    split_idx = int(n_rows * (1 - test_ratio))
    
    # Chronological partition (No random shuffling to avoid data leakage)
    train_df = model_df.iloc[:split_idx].copy()
    test_df = model_df.iloc[split_idx:].copy()
    
    # Extract feature matrices and target vectors
    X_train = train_df[feature_cols]
    y_train = train_df["target"]
    
    X_test = test_df[feature_cols]
    y_test = test_df["target"]
    
    X_predict = predict_set[feature_cols] if len(predict_set) > 0 else pd.DataFrame()
    
    # Display split statistics
    print(f"Dataset Chronological Split Completed:")
    print(f" - Train samples: {len(X_train)} ({train_df['date'].min().strftime('%Y-%m-%d')} to {train_df['date'].max().strftime('%Y-%m-%d')})")
    print(f" - Test samples:  {len(X_test)} ({test_df['date'].min().strftime('%Y-%m-%d')} to {test_df['date'].max().strftime('%Y-%m-%d')})")
    print(f" - Future prediction samples: {len(predict_set)}")
    
    return {
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "X_predict": X_predict,
        "train_dates": train_df["date"],
        "test_dates": test_df["date"],
        "predict_dates": predict_set["date"] if len(predict_set) > 0 else pd.Series()
    }
