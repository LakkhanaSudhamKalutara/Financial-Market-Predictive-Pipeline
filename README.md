# Colombo Stock Exchange (CSE) ML Predictive Pipeline & Streamlit Dashboard

A production-grade, highly polished machine learning and quantitative trading intelligence system designed for the **Colombo Stock Exchange (Sri Lanka)**. The pipeline automatically parses, cleans, and structures historical CSV trading data exported from brokerage systems (specifically optimized for **Bartleet Religare Securities** schemas), engineers an array of technical features, trains a **Random Forest Regressor** to forecast short-term prices, and serves an interactive, dark-themed **Streamlit dashboard** visualizing forecasting paths, signal logs, feature importances, and model diagnostics.

---

## 🌟 Project Overview & Architecture

### Purpose
In emerging financial markets like the Colombo Stock Exchange (CSE), liquidity regimes and trading gaps introduce high volatility. Standard time-series models (e.g., ARIMA or simple LSTM) often fail during sudden, volume-induced volatility shocks. 
This pipeline implements an ensemble **Random Forest** regression model that utilizes historical price lags, volume lags, moving averages, daily trading ranges (spreads), and short-term rolling volatilities to predict the **5-day forward-looking moving average** of closing prices. 

This formulation provides a robust and smooth trading target representing the trend of the subsequent week, filtering out short-term market noise while preserving directional trends.

### Technical Architecture
The codebase is structured as a highly modular, scalable Python package:

```mermaid
graph TD
    A[Bartleet Religare Securities CSV Export] -->|Ingestion & Cleaning| B(src/ingestion.py)
    B -->|Cleaned DataFrame| C(src/features.py)
    C -->|Engineered Features & Target| D{Temporal Dataset Splitter}
    D -->|Chronological Train/Test Splits| E(src/model.py)
    D -->|Latest 5 Un-labeled Days| F[Future Forecasting Window]
    E -->|Ensemble Training & Evaluation| G[Random Forest Regressor]
    G -->|Generate Diagnostic Forecasts| H(app.py - Streamlit UI)
    F -->|Apply Trained Model| G
    G -->|Out-of-Sample Prediction| H
    H -->|Interactive Visualizations| I[Plotly Charting Engine]
```

### Script Directory Structure
```text
Financial Market Predictive Pipeline/
├── data/                               # Directory containing historical data exports
│   └── JINS_historical_export.csv      # Standard target asset CSV (Janashakthi Insurance PLC)
├── src/
│   ├── __init__.py                     # Package initializer
│   ├── ingestion.py                    # Cleans and ingests Bartleet CSV exports
│   ├── features.py                     # Calculates technical indicators and handles time splitting
│   ├── model.py                        # RandomForestRegressor framework and validation scorers
│   └── utils.py                        # Mock data generator (Geometric Brownian Motion + shocks)
├── app.py                              # Premium dark-themed dashboard frontend
├── requirements.txt                    # Project dependencies
└── README.md                           # Documentation (This file)
```

---

## 📊 Quantitative Formulation & Mathematics

To prevent **look-ahead bias** and ensure predictive robustness, the targets and features are strictly aligned according to their temporal visibility.

### 1. Forecasting Target Variable ($y_t$)
Instead of forecasting a volatile single-day close, the target is the **5-day forward-looking moving average** of the closing price. 
For any trading day $t$, the target $y_t$ represents the average closing price over the *subsequent* five trading days ($t+1$ to $t+5$):

$$y_t = \frac{1}{5} \sum_{i=1}^{5} \text{Close}_{t+i}$$

In code, this is calculated by taking a standard rolling window average of size $5$ and shifting the series backward by $5$ indices:

```python
df["target"] = df["close"].rolling(window=5).mean().shift(-5)
```

> [!IMPORTANT]
> Because $y_t$ relies on prices from $t+1$ to $t+5$, the target variable $y_t$ is strictly **unavailable** for the latest 5 rows of the dataset (the most recent trading days). 
> The pipeline isolates these latest 5 rows into a separate **Out-of-Sample Forecasting Window** ($X_{\text{predict}}$) to generate future predictions.

### 2. Feature Matrix ($X_t$)
Features are calculated strictly using information known *at or before* trading day $t$ (index $t$ and prior), ensuring no future data leakage occurs.

| Feature Name | Formula / Mathematical Representation | Analytical Purpose |
| :--- | :--- | :--- |
| **Price Lags** | $\text{Lag}_i(\text{Close}_t) = \text{Close}_{t-i} \quad \text{for } i \in [1, 5]$ | Captures short-term price momentum and autocorrelation. |
| **Volume Lags** | $\text{Lag}_i(\text{Volume}_t) = \text{Volume}_{t-i} \quad \text{for } i \in [1, 5]$ | Tracks historical liquidity distribution. |
| **Simple Moving Average (SMA)** | $\text{SMA}_k(t) = \frac{1}{k} \sum_{j=0}^{k-1} \text{Close}_{t-j} \quad \text{for } k \in [5, 10, 20]$ | Establishes support, resistance levels, and historical price baselines. |
| **Historical Volatility** | $\sigma_k(t) = \sqrt{\frac{1}{k-1} \sum_{j=0}^{k-1} (\text{Close}_{t-j} - \text{SMA}_k(t))^2} \quad \text{for } k \in [5, 10]$ | Measures rolling standard deviation to capture expanding/contracting regimes. |
| **Volume SMA** | $\text{VolSMA}_k(t) = \frac{1}{k} \sum_{j=0}^{k-1} \text{Volume}_{t-j} \quad \text{for } k \in [5, 10]$ | Standards transaction liquidity trends. |
| **Spread** | $\text{Spread}_t = \text{High}_t - \text{Low}_t$ | Captures daily absolute trading ranges. |

---

## ⚡ Chronological Validation vs. Random Splitting

Standard ML validation strategies (such as random K-Fold cross-validation) shuffle records, causing **temporal data leakage**. In a stock market context, if a model trains on day $t+1$ and predicts day $t$, it utilizes future information to predict the past.

To bypass this, this pipeline enforces **Chronological Time-Series Splitting**:

1. **Prediction Set**: The final $5$ trading days (where target $y_t$ is `NaN`) are separated.
2. **Train/Test Chronological Partition**: The remaining historical rows are split at a fixed chronological index:
   - **Training Set (first $1 - \alpha$)**: e.g., the first 80% of chronological data, used to fit the Random Forest.
   - **Testing Set (subsequent $\alpha$)**: e.g., the final 20% of historical data, used for true out-of-sample validation.

```text
Time Vector ─────────────────────────────────────────────────────────────────────────────►
┌────────────────────────────────────────────────────────┬───────────────────┬───────────┐
│                    TRAINING SET (80%)                  │  TESTING SET (20%)│PREDICT SET│
│                                                        │                   │ (Latest 5)│
└────────────────────────────────────────────────────────┴───────────────────┴───────────┘
```

---

## ⚙️ Detailed Setup & Installation

Follow these steps to set up the Python environment and run the pipeline:

### 1. Prerequisite Checks
Ensure Python 3.9+ is installed on your operating system:
```bash
python3 --version
```

### 2. Create the Python Virtual Environment
Navigate to the root project directory and initialize a virtual environment named `.venv`:
```bash
# Propose running from root directory
cd "/Users/lakkhanasudhamkalutara/AI Projects/Financial Market Predictive Pipeline"
python3 -m venv .venv
```

### 3. Activation
Activate the environment to isolate project packages:
- **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  ```
- **Windows**:
  ```powershell
  .venv\Scripts\activate
  ```

### 4. Install Dependencies
Use `pip` to install all packages listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## 📈 Generating Mock Data & Running the Dashboard

### 1. Generating Mock CSE/Bartleet CSV Data
If you do not have an active CSE CSV export from Bartleet Religare Securities, you can generate a highly realistic dataset utilizing a Geometric Brownian Motion model.
Run the utility script directly:
```bash
python3 src/utils.py
```
> [!NOTE]
> This script writes a 500-day mock export for **Janashakthi Insurance PLC** (`JINS.N0000`) into `data/JINS_historical_export.csv`. 
> The mock data replicates broker peculiarities, formatting currency tags, numerical comma formatting, and minor trailing whitespaces to verify pipeline parser durability.

### 2. Launching the Streamlit Server
Launch the interactive dashboard locally:
```bash
streamlit run app.py
```
The server will boot and open a web browser tab at the standard URL: `http://localhost:8501`.

---

## 🔍 Module-by-Module Code Walkthrough

### 📂 `src/utils.py` (Mock Data Generator)
- **Role**: Simulates historical trading data.
- **Key Algorithms**:
  - **Geometric Brownian Motion (GBM)**: Generates price paths utilizing standard drifts and volatility distributions.
  - **Volumetric Volatility Shocks**: Introduces random volume spikes matching lognormal distributions that expand price volatility ($2.5\times$ increase) to simulate market shock regimes.
  - **CSV Formatting Anomalies**: Formats numbers with commas (e.g., `38,500.50`), injects spaces, and outputs date tags in `DD/MM/YYYY` formats.

### 📂 `src/ingestion.py` (Broker CSV Parser)
- **Role**: Standardizes and cleans incoming raw CSV files.
- **Key Algorithms**:
  - **Header Normalization**: Uses fuzzy column mappings to match different broker terminologies (e.g., mapping `"Last Traded Price"` and `"close"` to a standard `"close"` column).
  - **Regex Financial Cleaners**: Strips `"LKR"`, commas, and whitespace before casting to `float64`.
  - **Regional Date Parser**: Multi-format datetime analyzer with fallback checks.
  - **Missing Data Interpolation**: Implements forward-fills (`ffill`) followed by backward-fills (`bfill`) for price halts or weekend gaps, and fills empty volumes with `0`.

### 📂 `src/features.py` (Technical Indicators & Splitters)
- **Role**: Calculates input indicators and structures dataset splits.
- **Key Algorithms**:
  - **Target Engineer**: Rolling mean calculations shifted by $-5$ trading intervals.
  - **Technical Indicator Engines**: Calculates SMAs, standard-deviation-based volatilities, and daily ranges.
  - **Chronological Splitter**: Separates future predict subsets from validation splits chronologically to prevent data leakage.

### 📂 `src/model.py` (Random Forest Ensemble)
- **Role**: Handles regression model fitting, evaluation, and future scoring.
- **Key Algorithms**:
  - **RandomForestRegressor Ensemble**: Fits high-performance decision trees using multiple CPU threads.
  - **Financial Metrics Diagnostics**:
    - **MAE (Mean Absolute Error)**: $MAE = \frac{1}{n} \sum |y - \hat{y}|$ (LKR average error)
    - **RMSE (Root Mean Squared Error)**: $RMSE = \sqrt{\frac{1}{n} \sum (y - \hat{y})^2}$
    - **$R^2$ (Coefficient of Determination)**: Proportion of variance explained by model inputs.
    - **MAPE (Mean Absolute Percentage Error)**: $MAPE = \frac{100\%}{n} \sum \left| \frac{y - \hat{y}}{y} \right|$ (Safely filters zero values in target variables).
  - **Gini Feature Weight Index**: Extracts and ranks relative feature importances based on impurity reduction during node splits.

### 📂 `app.py` (Interactive Streamlit Interface)
- **Role**: Premium UI visualizer.
- **Key Features**:
  - **Dark-Theme CSS Overrides**: Injects a custom CSS design system offering sleek container panels, linear header gradients, glowing KPI card components, and stylized tab buttons.
  - **Dynamic Hyperparameter Tuning**: Sidebar sliders allowing adjustments to lags, tree quantities, max depths, and chronological test ratios, triggering real-time background model retraining.
  - **ML Trading Signals**: Calculates trading sentiment based on the percentage deviation between the final close price and the 5-day predicted average:
    $$\Delta\% = \frac{\hat{y}_{t+\text{future}} - \text{Close}_t}{\text{Close}_t} \times 100$$
    - 🟢 **BULLISH**: $\Delta\% > +1.5\%$ (Expected price growth)
    - 🔴 **BEARISH**: $\Delta\% < -1.5\%$ (Expected price decline)
    - 🟡 **NEUTRAL**: $-1.5\% \le \Delta\% \le +1.5\%$ (Consolidating trend)
  - **Advanced Plots**:
    - Interactive chronological line forecasts using Plotly.
    - Sentiment-colored volume bar charts (green for daily up-moves, red for down-moves).
    - Horizontal Gini feature rankings.
    - Perfect prediction y=x reference lines overlaying validation residuals.
