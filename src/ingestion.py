"""Ingestion and Preprocessing Module for Colombo Stock Exchange (CSE) exports.

This module provides robust parsing, cleaning, and normalization functions designed
specifically to process historical equity price exports from Bartleet Religare
Securities and other CSE trading systems. It standardizes varying column schemas
across brokers and outputs a clean, chronologically ordered, index-aligned DataFrame.
"""

import os
import pandas as pd
import numpy as np


def clean_numeric(series):
    """Cleans and standardizes formatted numerical columns from market exports.

    Casts a pandas Series of string representations containing thousands separators
    (commas), currency strings ("LKR"), extra spacing, or special empty characters,
    converting them into a standard float numeric representation.

    Args:
        series (pd.Series): A pandas Series containing numerical values formatted
            as strings.

    Returns:
        pd.Series: A pandas Series with all valid numbers converted to float64
            and invalid/empty entities replaced with np.nan.
    """
    if series is None or len(series) == 0:
        return series
    
    # 1. Cast series to string to safely invoke string operations.
    # Replace commas, local currency markings (LKR), and strip exterior padding.
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("LKR", "", regex=False)
        .str.strip()
    )
    
    # 2. Re-map regional representations of nulls (dashes, blanks) to np.nan.
    cleaned = cleaned.replace(["", "-", "None", "nan"], np.nan)
    
    # 3. Cast to numeric, forcing un-parseable anomalies to NaN.
    return pd.to_numeric(cleaned, errors="coerce")


def ingest_historical_data(filepath="data/JINS_historical_export.csv", ticker="JINS.N0000"):
    """Loads and standardizes historical stock market exports.

    Performs complete ingestion pipeline: verifies path existence, loads CSV,
    normalizes various raw column headers to standard lowercase identifiers,
    filters records matching the target ticker (using case-insensitive partial checks),
    cleans numeric columns, standardizes date formats, fills missing prices, and
    performs chronological sorting.

    Args:
        filepath (str): The path to the broker CSV export file.
            Defaults to "data/JINS_historical_export.csv".
        ticker (str): The security identifier or ticker symbol (e.g., "JINS.N0000").
            Defaults to "JINS.N0000".

    Returns:
        pd.DataFrame: A chronologically sorted, cleaned DataFrame containing
            columns: 'date', 'ticker', 'company', 'close', 'open', 'high', 'low',
            'volume', and 'turnover'.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        KeyError: If crucial columns ('date', 'ticker', 'close') cannot be found.
        ValueError: If filtering for the ticker yields an empty dataset.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Equities export file not found at {filepath}. Please ensure the file exists "
            f"or run the mock data generator (src/utils.py) first."
        )
        
    print(f"Ingesting CSE export from: {filepath} ...")
    
    # Load the raw CSV
    df = pd.read_csv(filepath)
    
    # Strip any accidental whitespace from raw CSV headers
    df.columns = [col.strip() for col in df.columns]
    
    # 1. Broker Mapping Schema:
    # Maps common structural variations across different CSE brokerage exports
    # (specifically Bartleet Religare Securities and general trading terminals).
    column_mappings = {
        "date": ["Trade Date", "Date", "trade_date", "date"],
        "ticker": ["Security Code", "Ticker", "Symbol", "security_code", "ticker", "symbol"],
        "company": ["Security Name", "Company Name", "Company", "security_name", "company_name"],
        "close": ["Last Traded Price (LKR)", "Last Traded Price", "Close Price (LKR)", "Close", "close", "last_traded_price"],
        "open": ["Open Price (LKR)", "Open Price", "Open", "open", "open_price"],
        "high": ["High Price (LKR)", "High Price", "High", "high", "high_price"],
        "low": ["Low Price (LKR)", "Low Price", "Low", "low", "low_price"],
        "volume": ["Share Volume", "Volume", "Quantity", "Qty", "volume", "share_volume", "qty"],
        "turnover": ["Turnover (LKR)", "Turnover", "turnover", "turnover_value"]
    }
    
    normalized_df = pd.DataFrame()
    
    # 2. Column Standardization:
    # Iterate through mapped candidate names to map them to canonical lowercase headers.
    for std_name, raw_candidates in column_mappings.items():
        matched = False
        for cand in raw_candidates:
            if cand in df.columns:
                normalized_df[std_name] = df[cand]
                matched = True
                break
        
        # Enforce presence of essential time-series components.
        if not matched and std_name in ["date", "ticker", "close"]:
            raise KeyError(
                f"Could not find a matching column for crucial variable '{std_name}' in the CSV. "
                f"Available columns are: {list(df.columns)}"
            )
            
    # Standardize optional columns that might be absent by initializing with NaN.
    for col in ["open", "high", "low", "volume", "turnover"]:
        if col not in normalized_df.columns:
            normalized_df[col] = np.nan
            
    # 3. Ticker Filtering:
    # Perform a case-insensitive partial substring match against both code and company name.
    normalized_df = normalized_df[
        normalized_df["ticker"].astype(str).str.contains(ticker, case=False, na=False) |
        normalized_df["company"].astype(str).str.contains(ticker, case=False, na=False)
    ].copy()
    
    if len(normalized_df) == 0:
        raise ValueError(
            f"No records found in CSV for ticker/security matching: '{ticker}'. "
            f"Available tickers: {df[df.columns[1]].unique() if len(df.columns) > 1 else 'None'}"
        )
        
    # 4. Data Cleansing & Conversions:
    # Clean up commas, trailing blanks, and parse to numeric types.
    numeric_cols = ["close", "open", "high", "low", "volume", "turnover"]
    for col in numeric_cols:
        normalized_df[col] = clean_numeric(normalized_df[col])
        
    # 5. Robust Date Parsing:
    # CSE exports generally use British/Sri Lankan 'DD/MM/YYYY' formatting.
    # Handles fallbacks for ISO 'YYYY-MM-DD' or mixed structural timestamps.
    try:
        normalized_df["date"] = pd.to_datetime(normalized_df["date"], format="%d/%m/%Y")
    except (ValueError, TypeError):
        try:
            normalized_df["date"] = pd.to_datetime(normalized_df["date"], format="mixed")
        except Exception:
            normalized_df["date"] = pd.to_datetime(normalized_df["date"])
            
    # Sort chronologically to preserve historical time-series dependency
    normalized_df = normalized_df.sort_values("date").reset_index(drop=True)
    
    # 6. Time-Series Forward-Fill / Backfill:
    # Fill in missing prices due to trading halts or market closures.
    normalized_df["close"] = normalized_df["close"].ffill().bfill()
    for col in ["open", "high", "low"]:
        normalized_df[col] = normalized_df[col].fillna(normalized_df["close"])
        
    # For missing volumes, default to 0 and calculate turnover dynamically.
    normalized_df["volume"] = normalized_df["volume"].fillna(0).astype(int)
    normalized_df["turnover"] = normalized_df["turnover"].fillna(
        normalized_df["close"] * normalized_df["volume"]
    )
    
    print(f"Data ingestion completed. Loaded {len(normalized_df)} rows for {ticker}.")
    return normalized_df


if __name__ == "__main__":
    # Standard testing routine
    from src.utils import generate_mock_cse_data
    mock_file = "data/JINS_historical_export.csv"
    if not os.path.exists(mock_file):
        generate_mock_cse_data(mock_file)
    df = ingest_historical_data(mock_file, "JINS")
    print(df.head())
