"""High-End Colombo Stock Exchange (CSE) ML Predictive Dashboard.

This Streamlit application acts as the interactive, premium UI of the quantitative
trading pipeline. It includes responsive metrics cards, Plotly charts for price/volume
trajectories, Gini feature importances, and analytical regression residuals.
The dashboard enables dynamic tuning of Random Forest hyperparameters and trading features 
on-the-fly, with immediate background retraining.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Import modular pipeline functions
from src.utils import generate_mock_cse_data
from src.ingestion import ingest_historical_data
from src.features import build_features, split_chronological
from src.model import train_prediction_model, predict_future

# ----------------- PAGE CONFIGURATION -----------------
# Establish screen properties for a modern, responsive layout
st.set_page_config(
    page_title="CSE ML Predictive Pipeline",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- PREMIUM DARK DESIGN SYSTEM -----------------
# Inject customized high-end styling elements using custom CSS
st.markdown("""
<style>
    /* Global application styling: deep midnight-blue background */
    .stApp {
        background-color: #0b0f19;
        color: #f3f4f6;
    }
    
    /* Sleek container panels: dark slate with soft borders and drop shadows */
    div.element-container [data-testid="stVerticalBlock"] > div {
        background: rgba(17, 24, 39, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    
    /* Typography & Headers: clean modern typography with emerald-blue linear gradients */
    h1 {
        background: linear-gradient(135deg, #3b82f6 0%, #10b981 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Inter', 'Outfit', sans-serif;
        font-weight: 800 !important;
        letter-spacing: -0.5px;
    }
    h2, h3 {
        font-family: 'Inter', sans-serif;
        font-weight: 600 !important;
        color: #e5e7eb !important;
    }
    
    /* Sleek quantitative KPI Card Values */
    [data-testid="stMetricValue"] {
        font-size: 2.2rem !important;
        font-weight: 700 !important;
        color: #60a5fa !important;
    }
    
    /* Custom grey lettering for metric labels */
    [data-testid="stMetricLabel"] {
        font-size: 0.9rem !important;
        color: #9ca3af !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Sidebar custom background: solid deep slate with clean separators */
    [data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    
    /* Interactive custom action buttons: linear gradient matching header styles */
    .stButton>button {
        background: linear-gradient(135deg, #2563eb 0%, #059669 100%) !important;
        color: white !important;
        border: none !important;
        padding: 10px 24px !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        transition: all 0.3s ease !important;
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
    }
    
    /* Clean, modern tabs layout styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        border-bottom: 2px solid transparent;
        color: #9ca3af;
        font-size: 16px;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #3b82f6;
    }
    .stTabs [aria-selected="true"] {
        color: #3b82f6 !important;
        border-bottom: 2px solid #3b82f6 !important;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- DATA PREPARATION -----------------
# Establish default filesystem destination for simulated brokerage records
DATA_PATH = "data/JINS_historical_export.csv"

# Automatically trigger mock data generation routine if CSV does not exist
if not os.path.exists(DATA_PATH):
    st.info("Generating realistic Colombo Stock Exchange historical market data...")
    generate_mock_cse_data(DATA_PATH)

# Main Application Headers
st.title("Colombo Stock Exchange (CSE) ML Price Predictor")
st.markdown("##### Powered by a Random Forest Regressor targeting short-term price movements (5-day moving average).")

# ----------------- SIDEBAR CONTROLS & PARAMS -----------------
st.sidebar.image("https://img.icons8.com/nolan/96/artificial-intelligence.png", width=64)
st.sidebar.markdown("### Model Configuration")

st.sidebar.markdown("#### Data settings")
# Allow end-user to type and filter tickers (e.g. JINS or JINS.N0000)
ticker = st.sidebar.text_input("Security / Ticker Filter", value="JINS.N0000")

st.sidebar.markdown("#### Feature parameters")
# Prior context parameters
price_lags = st.sidebar.slider("Price Lags (days)", min_value=1, max_value=10, value=5)
volume_lags = st.sidebar.slider("Volume Lags (days)", min_value=1, max_value=10, value=5)

st.sidebar.markdown("#### Random Forest Hyperparameters")
# Model hyperparameter tuners
n_estimators = st.sidebar.slider("Number of Trees", min_value=10, max_value=300, value=100, step=10)
max_depth = st.sidebar.slider("Maximum Depth", min_value=3, max_value=20, value=8)
test_ratio = st.sidebar.slider("Chronological Test Ratio", min_value=0.10, max_value=0.50, value=0.20, step=0.05)

st.sidebar.markdown("---")
st.sidebar.markdown("⚡ *Developed by Lead Quantitative Developer*")

# ----------------- PIPELINE EXECUTION -----------------
@st.cache_data(ttl=600)
def load_and_preprocess(filepath, ticker_str):
    """Loads, cleans, and structures historical CSV data using background caching.

    Caches the ingestion operations for up to 10 minutes to ensure fast execution
    during sidebar adjustments.

    Args:
        filepath (str): Path to CSV export data.
        ticker_str (str): The target ticker symbol.

    Returns:
        pd.DataFrame: Cleaned, filtered historical pricing DataFrame.
    """
    try:
        return ingest_historical_data(filepath, ticker_str)
    except Exception as e:
        st.error(f"Error ingesting data: {e}")
        return None

# Load the raw cleaned dataframe
raw_df = load_and_preprocess(DATA_PATH, ticker)

if raw_df is not None:
    # 1. Feature Engineering Step:
    featured_df = build_features(raw_df, price_lags=price_lags, volume_lags=volume_lags)
    
    # Extract the exact feature list for model building (match lag, sma, spread, volatility markers)
    feature_cols = [c for c in featured_df.columns if "lag" in c or "sma" in c or "volatility" in c or "spread" in c]
    
    # 2. Chronological Splitting Step:
    split_data = split_chronological(featured_df, feature_cols, test_ratio=test_ratio)
    
    # 3. Model Training & Diagnostics Generation:
    model, metrics, importances = train_prediction_model(
        split_data["X_train"], split_data["y_train"],
        split_data["X_test"], split_data["y_test"],
        n_estimators=n_estimators, max_depth=max_depth
    )
    
    # 4. In-Sample and Out-of-Sample Predictions:
    train_preds = model.predict(split_data["X_train"])
    test_preds = model.predict(split_data["X_test"])
    predict_preds = predict_future(model, split_data["X_predict"])
    
    # 5. Coordinate Alignments for Plots:
    # Calculate ground truth rolling average
    raw_df["Actual 5d MA"] = raw_df["close"].rolling(5).mean()
    
    # Map predictions back to the main DataFrame by index dates
    train_dates = split_data["train_dates"]
    raw_df.loc[raw_df["date"].isin(train_dates), "Model 5d MA (Train)"] = train_preds
    
    # For test set
    test_dates = split_data["test_dates"]
    raw_df.loc[raw_df["date"].isin(test_dates), "Model 5d MA (Test)"] = test_preds
    
    # For out-of-sample forward-looking forecast
    predict_dates = split_data["predict_dates"]
    if len(predict_dates) > 0:
        raw_df.loc[raw_df["date"].isin(predict_dates), "Forecasted 5d MA"] = predict_preds
    
    # Retrieve latest metrics
    latest_close = raw_df["close"].iloc[-1]
    
    # 6. ML-Backed Quantitative Signal Generation:
    # Signals are computed based on the percentage deviation of the 5-day predicted
    # average (next 5 days) relative to the final closing price:
    # deviation = ((Predicted 5d MA - Close_t) / Close_t) * 100
    if len(predict_preds) > 0:
        latest_predicted_ma = predict_preds[-1]
        price_delta = latest_predicted_ma - latest_close
        pct_delta = (price_delta / latest_close) * 100
        
        # Bullish signal if deviation exceeds +1.5%
        if pct_delta > 1.5:
            signal = "BULLISH 🚀"
            signal_color = "#10b981"  # Emerald Green
        # Bearish signal if deviation drops below -1.5%
        elif pct_delta < -1.5:
            signal = "BEARISH 📉"
            signal_color = "#ef4444"  # Vivid Red
        # Neutral signal otherwise
        else:
            signal = "NEUTRAL ⚖️"
            signal_color = "#f59e0b"  # Golden Yellow
    else:
        latest_predicted_ma = np.nan
        pct_delta = np.nan
        signal = "INSUFFICIENT DATA"
        signal_color = "#6b7280"
        
    # ----------------- DASHBOARD METRICS SECTION -----------------
    # Generate responsive 5-column layout for high-end KPI presentation
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric(
            label="Latest Price (LKR)",
            value=f"{latest_close:,.2f}",
            delta=f"{(latest_close - raw_df['close'].iloc[-2]):+.2f} Today"
        )
    with col2:
        st.metric(
            label="Predicted 5d Avg",
            value=f"{latest_predicted_ma:,.2f}" if not np.isnan(latest_predicted_ma) else "N/A",
            delta=f"{pct_delta:+.2f}%" if not np.isnan(pct_delta) else "N/A"
        )
    with col3:
        # Styled panel card for signal display
        st.markdown(
            f"<div style='text-align: center; border-radius: 8px; padding: 5px; background: rgba(30, 41, 59, 0.6);'>"
            f"<p style='margin: 0; font-size: 0.8rem; color: #9ca3af; letter-spacing: 0.5px; text-transform: uppercase;'>Signal</p>"
            f"<h2 style='margin: 5px 0 0 0; color: {signal_color} !important; font-size: 1.8rem; font-weight: bold;'>{signal}</h2>"
            f"</div>",
            unsafe_allow_html=True
        )
    with col4:
        st.metric(
            label="Model R² Score (Test)",
            value=f"{metrics['test_r2']:.4f}",
            delta=f"Train: {metrics['train_r2']:.2f}"
        )
    with col5:
        st.metric(
            label="Model MAPE (Test)",
            value=f"{metrics['test_mape']:.2f}%",
            delta=f"Train: {metrics['train_mape']:.2f}%",
            delta_color="inverse"
        )

    # ----------------- TABBED ANALYTICAL SECTIONS -----------------
    tab_forecast, tab_features, tab_data = st.tabs(["🔮 Forecast & Price Path", "📊 Model Analysis & Features", "📁 Explore Dataset"])
    
    with tab_forecast:
        # Plotly chart: Visualizes the stock price trajectory, the ground-truth MA, and forecast outcomes
        fig = go.Figure()
        
        # Plot 1: Closing Prices (semi-transparent light cyan line)
        fig.add_trace(go.Scatter(
            x=raw_df["date"],
            y=raw_df["close"],
            name="Actual Close",
            line=dict(color="#38bdf8", width=1.5),
            opacity=0.75
        ))
        
        # Plot 2: Ground-truth 5-day moving average (solid emerald line)
        fig.add_trace(go.Scatter(
            x=raw_df["date"],
            y=raw_df["Actual 5d MA"],
            name="Actual 5-Day Moving Avg",
            line=dict(color="#10b981", width=2),
            opacity=0.85
        ))
        
        # Plot 3: Validation Forecasts (dashed golden line)
        fig.add_trace(go.Scatter(
            x=raw_df["date"],
            y=raw_df["Model 5d MA (Test)"],
            name="Test Set Forecast (MA)",
            line=dict(color="#f59e0b", width=2.5, dash="dash"),
        ))
        
        # Plot 4: Out-of-Sample Predictions (dotted rose-pink line with diamond markers)
        if len(predict_dates) > 0:
            fig.add_trace(go.Scatter(
                x=raw_df["date"],
                y=raw_df["Forecasted 5d MA"],
                name="Out-of-Sample 5d Forecast (Next 5 Days)",
                line=dict(color="#ec4899", width=3, dash="dot"),
                marker=dict(size=8, symbol="diamond", color="#ec4899")
            ))
            
        fig.update_layout(
            title=dict(
                text=f"Stock Price and 5-Day Moving Average Forecast ({ticker})",
                font=dict(size=18, color="#e5e7eb")
            ),
            plot_bgcolor="rgba(15, 23, 42, 0.5)",
            paper_bgcolor="rgba(0, 0, 0, 0)",
            xaxis=dict(
                gridcolor="rgba(255, 255, 255, 0.05)",
                tickfont=dict(color="#9ca3af"),
                rangeslider=dict(visible=False)
            ),
            yaxis=dict(
                gridcolor="rgba(255, 255, 255, 0.05)",
                tickfont=dict(color="#9ca3af"),
                title="Price in LKR",
                titlefont=dict(color="#9ca3af")
            ),
            legend=dict(
                font=dict(color="#d1d5db"),
                bgcolor="rgba(15, 23, 42, 0.8)",
                bordercolor="rgba(255, 255, 255, 0.1)",
                borderwidth=1
            ),
            height=550,
            margin=dict(l=40, r=40, t=50, b=40)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # ----------------- VOLUME BAR PLOT -----------------
        # Generate color mapping: Emerald if daily price returns >= 0 else Vivid Red
        fig_vol = go.Figure()
        
        returns = raw_df["close"].pct_change()
        vol_colors = ["rgba(16, 185, 129, 0.6)" if r >= 0 else "rgba(239, 68, 68, 0.6)" for r in returns]
        
        fig_vol.add_trace(go.Bar(
            x=raw_df["date"],
            y=raw_df["volume"],
            name="Volume",
            marker_color=vol_colors
        ))
        
        fig_vol.update_layout(
            title=dict(
                text="Share Trading Volume & Sentiment Bars",
                font=dict(size=16, color="#e5e7eb")
            ),
            plot_bgcolor="rgba(15, 23, 42, 0.5)",
            paper_bgcolor="rgba(0, 0, 0, 0)",
            xaxis=dict(
                gridcolor="rgba(255, 255, 255, 0.05)",
                tickfont=dict(color="#9ca3af")
            ),
            yaxis=dict(
                gridcolor="rgba(255, 255, 255, 0.05)",
                tickfont=dict(color="#9ca3af"),
                title="Volume",
                titlefont=dict(color="#9ca3af")
            ),
            height=220,
            margin=dict(l=40, r=40, t=40, b=30),
            showlegend=False
        )
        
        st.plotly_chart(fig_vol, use_container_width=True)
 
    with tab_features:
        col_f1, col_f2 = st.columns(2)
        
        with col_f1:
            st.markdown("### Random Forest Feature Importance")
            st.markdown("Which technical variables contributed most to the model's price prediction?")
            
            # Feature Importance Horizontal Bar Plot: Displays top 12 indicators based on split Gini impurity
            fig_importances = px.bar(
                importances.head(12),
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale="Viridis",
                labels={"Feature": "Predictor", "Importance": "Relative Score"}
            )
            
            fig_importances.update_layout(
                plot_bgcolor="rgba(15, 23, 42, 0.5)",
                paper_bgcolor="rgba(0, 0, 0, 0)",
                xaxis=dict(gridcolor="rgba(255, 255, 255, 0.05)", tickfont=dict(color="#9ca3af")),
                yaxis=dict(autorange="reversed", tickfont=dict(color="#9ca3af")),
                height=450,
                coloraxis_showscale=False,
                margin=dict(l=40, r=40, t=20, b=20)
            )
            
            st.plotly_chart(fig_importances, use_container_width=True)
            
        with col_f2:
            st.markdown("### Residuals Analysis (Actual vs. Predicted)")
            st.markdown("Assessing the regression fit accuracy on the chronological test split.")
            
            y_test_vals = split_data["y_test"]
            
            fig_residuals = go.Figure()
            
            # Plot perfect prediction reference line (y=x)
            min_val = min(y_test_vals.min(), test_preds.min())
            max_val = max(y_test_vals.max(), test_preds.max())
            fig_residuals.add_trace(go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                name="Perfect Prediction Line",
                line=dict(color="rgba(255, 255, 255, 0.3)", dash="dash")
            ))
            
            # Scatter plot of test predictions vs actual targets
            fig_residuals.add_trace(go.Scatter(
                x=y_test_vals,
                y=test_preds,
                mode="markers",
                name="Test Instances",
                marker=dict(color="#60a5fa", size=7, opacity=0.7, line=dict(width=1, color="rgba(0, 0, 0, 0.3)"))
            ))
            
            fig_residuals.update_layout(
                plot_bgcolor="rgba(15, 23, 42, 0.5)",
                paper_bgcolor="rgba(0, 0, 0, 0)",
                xaxis=dict(
                    gridcolor="rgba(255, 255, 255, 0.05)",
                    tickfont=dict(color="#9ca3af"),
                    title="Actual 5-Day Moving Avg (LKR)",
                    titlefont=dict(color="#9ca3af")
                ),
                yaxis=dict(
                    gridcolor="rgba(255, 255, 255, 0.05)",
                    tickfont=dict(color="#9ca3af"),
                    title="Predicted 5-Day Moving Avg (LKR)",
                    titlefont=dict(color="#9ca3af")
                ),
                height=450,
                margin=dict(l=40, r=40, t=20, b=20),
                legend=dict(
                    font=dict(color="#d1d5db"),
                    bgcolor="rgba(15, 23, 42, 0.8)",
                    bordercolor="rgba(255, 255, 255, 0.1)"
                )
            )
            
            st.plotly_chart(fig_residuals, use_container_width=True)
 
    with tab_data:
        st.markdown("### Preprocessed Data & Signal Logs")
        st.markdown("Explore or download the preprocessed historical pricing table containing engineered features.")
        
        # Select standard columns for visualization and download
        export_df = raw_df[[
            "date", "ticker", "company", "open", "high", "low", "close", "volume", 
            "Actual 5d MA", "Model 5d MA (Test)", "Forecasted 5d MA"
        ]].copy()
        
        # Format datetimes as clean date string representations
        export_df["date"] = export_df["date"].dt.strftime("%Y-%m-%d")
        
        st.dataframe(
            export_df.sort_values("date", ascending=False),
            use_container_width=True,
            height=400
        )
        
        # Provide interactive download CSV button
        csv_data = export_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Dataset (CSV)",
            data=csv_data,
            file_name=f"{ticker}_ML_Pipeline_Export.csv",
            mime="text/csv"
        )
else:
    st.warning("Please check your historical data CSV path or ticker selection. No data was loaded.")
