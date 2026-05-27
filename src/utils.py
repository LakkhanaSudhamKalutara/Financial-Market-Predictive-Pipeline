"""Utility module for the Colombo Stock Exchange (CSE) ML predictive pipeline.

This module provides helper utilities, specifically a robust mock data generator
that simulates historical trading exports from Bartleet Religare Securities for
testing the pipeline without requiring live production database connections.
"""

import os
import csv
import random
from datetime import datetime, timedelta


def generate_mock_cse_data(filepath="data/JINS_historical_export.csv", num_days=500):
    """Generates a realistic mock CSV representing a CSE trading export.

    Simulates a CSV data export from Bartleet Religare Securities for Janashakthi
    Insurance PLC (Ticker: JINS.N0000). The price path is generated using a
    Geometric Brownian Motion (GBM) process incorporating mean reversion and volume
    spikes. To verify the ingestion parser's robustness, the numerical values
    include typical formatting quirks found in brokerage platform exports (e.g.,
    commas, leading/trailing whitespace, currency strings).

    Args:
        filepath (str): The destination path where the CSV will be written.
            Defaults to "data/JINS_historical_export.csv".
        num_days (int): The number of historical trading days to simulate.
            Defaults to 500.

    Returns:
        None: Writes the generated mock dataset directly to the specified file.
    """
    # Create the parent directory structure if it doesn't already exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Establish starting baseline metrics for Janashakthi Insurance PLC (JINS)
    ticker = "JINS.N0000"
    company_name = "JANASHAKTHI INSURANCE PLC"
    current_price = 38.50  # Baseline LKR price
    
    # Generate business days (skipping weekends to mimic actual trading calendars)
    dates = []
    current_date = datetime.now() - timedelta(days=num_days * 1.5)
    while len(dates) < num_days:
        # Weekday indexing: 0 = Monday, ..., 4 = Friday, 5 = Saturday, 6 = Sunday
        if current_date.weekday() < 5:
            dates.append(current_date)
        current_date += timedelta(days=1)
    
    # Ensure chronological order for chronological GBM path generation
    dates.sort()
    
    # List to store the generated records
    rows = []
    
    # Quantitative path parameters
    drift = 0.0002      # Slight daily upward trend drift
    volatility = 0.025  # Standard daily volatility of price return
    
    for i, dt in enumerate(dates):
        # 1. Price Path Simulation: Geometric Brownian Motion (GBM)
        # dS = S * (mu*dt + sigma*dW) where dW is a Wiener process increment
        pct_change = random.normalvariate(drift, volatility)
        
        # 2. Volume-Induced Volatility Shocks:
        # High trading volume spikes represent market sentiment changes, causing larger price swings.
        volume_shock = random.random() > 0.95
        if volume_shock:
            # Lognormal distribution for trading volume (high-volume regime)
            volume = int(random.lognormvariate(13.5, 0.8))  
            # Volatility increases significantly during volume shocks (2.5x normal volatility)
            pct_change += random.normalvariate(drift, volatility * 2.5)
        else:
            # Lognormal distribution for trading volume (normal trading regime)
            volume = int(random.lognormvariate(11.0, 0.5))  
            
        prev_price = current_price
        current_price = prev_price * (1 + pct_change)
        
        # Constrain simulated stock price to realistic bounds (Sri Lankan Rupees)
        current_price = max(15.0, min(current_price, 85.0))
        
        # Calculate daily OHLC (Open, High, Low, Close) metrics based on simulated drift
        close_price = round(current_price, 2)
        open_price = round(prev_price * (1 + random.normalvariate(0, 0.005)), 2)
        # Ensure high is strictly the maximum of open and close plus a random upward swing
        high_price = round(max(open_price, close_price) * (1 + abs(random.normalvariate(0, 0.008))), 2)
        # Ensure low is strictly the minimum of open and close minus a random downward swing
        low_price = round(min(open_price, close_price) * (1 - abs(random.normalvariate(0, 0.008))), 2)
        
        # Total LKR turnover for the day
        turnover = round(close_price * volume, 2)
        
        # 3. Simulate CSV Export Quirks:
        # Brokerage systems format dates and numerical values with regional settings.
        # Sri Lanka CSE exports use DD/MM/YYYY date formatting.
        date_str = dt.strftime("%d/%m/%Y")
        
        # Format prices and financial amounts with thousands separators
        price_fmt = f"{close_price:,.2f}"
        open_fmt = f"{open_price:,.2f}"
        high_fmt = f"{high_price:,.2f}"
        low_fmt = f"{low_price:,.2f}"
        volume_fmt = f"{volume:,}"
        turnover_fmt = f"{turnover:,.2f}"
        
        # Introduce whitespace anomalies to replicate dirty CSV data inputs
        if random.random() > 0.98:
            volume_fmt = f" {volume_fmt} "  # Leading/trailing whitespace
            
        rows.append({
            "Trade Date": date_str,
            "Security Code": ticker,
            "Security Name": company_name,
            "Open Price (LKR)": open_fmt,
            "High Price (LKR)": high_fmt,
            "Low Price (LKR)": low_fmt,
            "Last Traded Price (LKR)": price_fmt,
            "Share Volume": volume_fmt,
            "Turnover (LKR)": turnover_fmt
        })
        
    # Standard headers found in Bartleet Religare Securities CSE exports
    headers = [
        "Trade Date", "Security Code", "Security Name", 
        "Open Price (LKR)", "High Price (LKR)", "Low Price (LKR)", 
        "Last Traded Price (LKR)", "Share Volume", "Turnover (LKR)"
    ]
    
    # Save the structured records into the target CSV file
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
        
    print(f"Mock CSE export successfully written to {filepath} with {num_days} rows.")


if __name__ == "__main__":
    generate_mock_cse_data()
