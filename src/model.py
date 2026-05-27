"""Machine Learning Model Training and Inference Module.

This module houses the training and evaluation framework for the Random Forest 
Regression model. It includes performance scoring utilizing financial standard
metrics (MAE, RMSE, MAPE, R2) and feature importance analysis.
"""

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd
import numpy as np


def train_prediction_model(X_train, y_train, X_test, y_test, n_estimators=100, max_depth=10, random_state=42):
    """Trains a Random Forest Regressor and evaluates its forecasting accuracy.

    Initializes the Scikit-Learn RandomForestRegressor ensemble model, fits it 
    on the training data, and generates predictions for both training and testing
    splits. Computes a standard suite of evaluation metrics:
      - Mean Absolute Error (MAE): Average absolute prediction error.
      - Root Mean Squared Error (RMSE): Square root of average squared errors,
        penalizing larger variance deviations.
      - Coefficient of Determination (R^2): Proportion of target variance 
        explained by the technical indicators.
      - Mean Absolute Percentage Error (MAPE): Percentage measurement of prediction 
        deviations, adjusted to avoid division by zero.
    Finally, extracts the relative predictive importances of all technical indicators.

    Args:
        X_train (pd.DataFrame): Training feature matrix.
        y_train (pd.Series): Training target values (5-day rolling average).
        X_test (pd.DataFrame): Testing feature matrix.
        y_test (pd.Series): Testing target values (5-day rolling average).
        n_estimators (int): The number of decision trees in the ensemble forest.
            Defaults to 100.
        max_depth (int): The maximum depth allowed for each decision tree.
            Defaults to 10.
        random_state (int): Seed used by the random number generator for reproducibility.
            Defaults to 42.

    Returns:
        tuple: A tuple containing:
            - model (RandomForestRegressor): The trained ensemble regressor.
            - metrics (dict): A dictionary containing MAE, RMSE, MAPE, and R2
              scores for both training and testing datasets.
            - feature_importances (pd.DataFrame): A DataFrame showing technical
              indicators sorted by their relative Gini importance score.
    """
    # 1. Model Initialization:
    # Initialize Random Forest Regressor using all available CPU threads (n_jobs=-1) for efficiency.
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1  
    )
    
    # 2. Model Fitting:
    print(f"Training Random Forest (estimators={n_estimators}, max_depth={max_depth})...")
    model.fit(X_train, y_train)
    
    # 3. Predict on training and validation splits
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)
    
    # 4. Standard Regression Metrics:
    metrics = {
        "train_mae": mean_absolute_error(y_train, train_preds),
        "train_rmse": np.sqrt(mean_squared_error(y_train, train_preds)),
        "train_r2": r2_score(y_train, train_preds),
        
        "test_mae": mean_absolute_error(y_test, test_preds),
        "test_rmse": np.sqrt(mean_squared_error(y_test, test_preds)),
        "test_r2": r2_score(y_test, test_preds),
    }
    
    # 5. Mean Absolute Percentage Error (MAPE) Calculation:
    # Safely handle potential division by zero by filtering out elements where target values are zero.
    non_zero_train = y_train != 0
    non_zero_test = y_test != 0
    
    metrics["train_mape"] = np.mean(np.abs((y_train[non_zero_train] - train_preds[non_zero_train]) / y_train[non_zero_train])) * 100
    metrics["test_mape"] = np.mean(np.abs((y_test[non_zero_test] - test_preds[non_zero_test]) / y_test[non_zero_test])) * 100
    
    # Print evaluation metrics report to stdout
    print("\nModel Evaluation Summary:")
    print(f" - Train MAE:  {metrics['train_mae']:.4f} LKR | Test MAE:  {metrics['test_mae']:.4f} LKR")
    print(f" - Train RMSE: {metrics['train_rmse']:.4f} LKR | Test RMSE: {metrics['test_rmse']:.4f} LKR")
    print(f" - Train MAPE: {metrics['train_mape']:.2f}%     | Test MAPE: {metrics['test_mape']:.2f}%")
    print(f" - Train R2:   {metrics['train_r2']:.4f}      | Test R2:   {metrics['test_r2']:.4f}")
    
    # 6. Feature Importance Extraction:
    # Retrieve features and their relative weights assigned by Random Forest split impurity (Gini).
    feature_importances = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False).reset_index(drop=True)
    
    return model, metrics, feature_importances


def predict_future(model, X_predict):
    """Generates short-term forward predictions using the trained model.

    Computes predictions on the un-labeled future prediction matrix.

    Args:
        model (RandomForestRegressor): The trained Random Forest model.
        X_predict (pd.DataFrame): Feature matrix representing the future out-of-sample
            forecasting window (typically the most recent 5 trading days).

    Returns:
        np.array: Forecasted price values. Returns an empty numpy array if the
            prediction matrix is empty.
    """
    if X_predict is None or len(X_predict) == 0:
        return np.array([])
    return model.predict(X_predict)
