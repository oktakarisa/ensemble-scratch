#!/usr/bin/env python3
"""
Simple Ensemble Learning Execution Script
========================================

This is a simplified version of run.py that demonstrates the key concepts
without complex dependencies or potential Windows-specific issues.

Usage:
    python run_simple.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import warnings

warnings.filterwarnings('ignore')
np.random.seed(123)  # Match notebook random seed

def generate_data():
    """Generate synthetic House Prices dataset (matching notebook execution)."""
    print("Generating realistic House Prices dataset...")
    
    # Use same synthetic data generation as notebook (seed 123 already set globally)
    n_samples = 1460
    
    GrLivArea = np.random.gamma(shape=3, scale=500, size=n_samples) + 500
    GrLivArea = np.clip(GrLivArea, 500, 5500).astype(int)
    
    YearBuilt = np.random.choice(
        range(1872, 2011),
        size=n_samples,
        p=np.linspace(0.2, 1.0, 2011-1872) / np.linspace(0.2, 1.0, 2011-1872).sum()
    )
    
    # Realistic price relationships (matching notebook)
    SalePrice = (
        50000 +
        GrLivArea * 100 +
        (YearBuilt - 1872) * 1000 +
        (GrLivArea * (YearBuilt - 1950) / 100) +
        np.random.normal(0, 30000, n_samples)
    )
    SalePrice = np.clip(SalePrice, 50000, 800000).astype(int)
    
    df = pd.DataFrame({
        'GrLivArea': GrLivArea,
        'YearBuilt': YearBuilt,
        'SalePrice': SalePrice
    })
    
    print(f"Generated {n_samples} samples with realistic relationships")
    return df

def prepare_data(df):
    """Split and scale data with diverse preprocessing."""
    from sklearn.preprocessing import PolynomialFeatures, MinMaxScaler
    
    X = df[['GrLivArea', 'YearBuilt']].copy()
    y = df['SalePrice'].copy()
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Standard scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Log transformation
    scaler_log = StandardScaler()
    X_train_log = np.log1p(X_train)  # log(1+x) to handle zeros
    X_val_log = np.log1p(X_val)
    X_train_log_scaled = scaler_log.fit_transform(X_train_log)
    X_val_log_scaled = scaler_log.transform(X_val_log)
    
    # Polynomial features
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_val_poly = poly.transform(X_val)
    scaler_poly = StandardScaler()
    X_train_poly_scaled = scaler_poly.fit_transform(X_train_poly)
    X_val_poly_scaled = scaler_poly.transform(X_val_poly)
    
    # MinMax scaling
    minmax_scaler = MinMaxScaler()
    X_train_minmax = minmax_scaler.fit_transform(X_train)
    X_val_minmax = minmax_scaler.transform(X_val)
    
    print(f"Training: {len(X_train)} samples")
    print(f"Validation: {len(X_val)} samples")
    
    return {
        'standard': (X_train_scaled, X_val_scaled),
        'log': (X_train_log_scaled, X_val_log_scaled),
        'poly': (X_train_poly_scaled, X_val_poly_scaled),
        'minmax': (X_train_minmax, X_val_minmax),
        'y_train': y_train,
        'y_val': y_val
    }

def train_base_models(data_dict):
    """Train base models with diverse preprocessing."""
    X_train_std, X_val_std = data_dict['standard']
    X_train_log, X_val_log = data_dict['log']
    X_train_poly, X_val_poly = data_dict['poly']
    X_train_minmax, X_val_minmax = data_dict['minmax']
    y_train = data_dict['y_train']
    y_val = data_dict['y_val']
    
    # Define base models with their specific preprocessing (matching notebook exactly)
    base_models_config = [
        ('Linear Regression (standard)', LinearRegression(), X_train_std, X_val_std),
        ('Ridge (alpha=1.0, standard)', Ridge(alpha=1.0, random_state=42), X_train_std, X_val_std),
        ('Ridge (alpha=10.0, standard)', Ridge(alpha=10.0, random_state=42), X_train_std, X_val_std),
        ('Ridge (alpha=1.0, log)', Ridge(alpha=1.0, random_state=42), X_train_log, X_val_log),
        ('Linear Regression (log)', LinearRegression(), X_train_log, X_val_log),
        ('Ridge (alpha=1.0, poly)', Ridge(alpha=1.0, random_state=42), X_train_poly, X_val_poly),
        ('Linear Regression (poly)', LinearRegression(), X_train_poly, X_val_poly),
        ('Ridge (alpha=5.0, minmax)', Ridge(alpha=5.0, random_state=42), X_train_minmax, X_val_minmax),
        ('Decision Tree (max_depth=5)', DecisionTreeRegressor(max_depth=5, random_state=42), X_train_std, X_val_std),
    ]
    
    results = {}
    predictions = {}
    
    print("\nBase Models Performance:")
    for name, model, X_tr, X_v in base_models_config:
        model.fit(X_tr, y_train)
        pred = model.predict(X_v)
        mse = mean_squared_error(y_val, pred)
        
        results[name] = mse
        predictions[name] = pred
        
        print(f"  {name:40s} MSE = {mse:,.0f}")
    
    best_model = min(results.items(), key=lambda x: x[1])
    print(f"\nBest model: {best_model[0]}")
    print(f"Best model MSE: {best_model[1]:,.0f}")
    
    return predictions, results, best_model[1], y_val

def blending_example(predictions, y_val, best_mse):
    """Simple blending example."""
    print("\n" + "="*50)
    print("BLENDING ENSEMBLE")
    print("="*50)
    
    # Average all predictions
    all_preds = np.array(list(predictions.values()))
    ensemble_pred = np.mean(all_preds, axis=0)
    ensemble_mse = mean_squared_error(y_val, ensemble_pred)
    
    improvement = best_mse - ensemble_mse
    improvement_pct = (improvement / best_mse) * 100
    
    print(f"Ensemble MSE: {ensemble_mse:,.0f}")
    print(f"Best Single MSE: {best_mse:,.0f}")
    print(f"Improvement: {improvement:,.0f} ({improvement_pct:.2f}%)")
    
    if improvement > 0:
        print("SUCCESS: Blending improves performance!")
    else:
        print("No improvement with blending")
    
    return ensemble_mse, improvement > 0

def bagging_example(X_train, X_val, y_train, y_val, best_mse):
    """Simple bagging example."""
    print("\n" + "="*50)
    print("BAGGING ENSEMBLE")
    print("="*50)
    
    # Single decision tree
    single_tree = DecisionTreeRegressor(max_depth=10, random_state=42)
    single_tree.fit(X_train, y_train)
    single_pred = single_tree.predict(X_val)
    single_mse = mean_squared_error(y_val, single_pred)
    
    print(f"Single Tree MSE: {single_mse:,.0f}")
    
    # Bagging ensemble
    n_estimators = 20
    bag_predictions = []
    
    for i in range(n_estimators):
        # Bootstrap sample
        indices = np.random.choice(len(X_train), size=len(X_train), replace=True)
        X_boot = X_train[indices]
        y_boot = y_train.iloc[indices] if hasattr(y_train, 'iloc') else y_train[indices]
        
        # Train tree
        tree = DecisionTreeRegressor(max_depth=10, random_state=42+i)
        tree.fit(X_boot, y_boot)
        pred = tree.predict(X_val)
        bag_predictions.append(pred)
    
    # Average predictions
    bag_pred = np.mean(bag_predictions, axis=0)
    bag_mse = mean_squared_error(y_val, bag_pred)
    
    improvement = best_mse - bag_mse
    improvement_pct = (improvement / best_mse) * 100
    
    print(f"Bagging Ensemble MSE: {bag_mse:,.0f}")
    print(f"Improvement vs Best: {improvement:,.0f} ({improvement_pct:.2f}%)")
    
    if improvement > 0:
        print("SUCCESS: Bagging improves performance!")
    else:
        print("No improvement with bagging")
    
    return bag_mse, improvement > 0

def stacking_example(X_train, X_val, y_train, y_val, best_mse):
    """Simple stacking example."""
    from sklearn.svm import SVR
    
    print("\n" + "="*50)
    print("STACKING ENSEMBLE")
    print("="*50)
    
    # Base models
    base_models = [
        ('Ridge', Ridge(alpha=1.0)),
        ('SVR', SVR(kernel='rbf', C=1.0))
    ]
    
    # Meta model
    meta_model = LinearRegression()
    
    # Cross-validation setup
    n_folds = 3
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    # Generate meta-features
    meta_features = np.zeros((len(X_train), len(base_models)))
    meta_features_val = np.zeros((len(X_val), len(base_models)))
    
    print("Training base models...")
    
    for i, (name, model) in enumerate(base_models):
        # Train on full data for validation predictions
        model.fit(X_train, y_train)
        meta_features_val[:, i] = model.predict(X_val)
        
        # Generate out-of-fold predictions
        oof_pred = np.zeros(len(X_train))
        for train_idx, val_idx in kf.split(X_train):
            X_fold_train, X_fold_val = X_train[train_idx], X_train[val_idx]
            y_fold_train = y_train.iloc[train_idx] if hasattr(y_train, 'iloc') else y_train[train_idx]
            
            fold_model = type(model)(**model.get_params())
            fold_model.fit(X_fold_train, y_fold_train)
            oof_pred[val_idx] = fold_model.predict(X_fold_val)
        
        meta_features[:, i] = oof_pred
    
    # Train meta-model
    meta_model.fit(meta_features, y_train)
    
    # Make predictions
    stacking_pred = meta_model.predict(meta_features_val)
    stacking_mse = mean_squared_error(y_val, stacking_pred)
    
    improvement = best_mse - stacking_mse
    improvement_pct = (improvement / best_mse) * 100
    
    print(f"Stacking Ensemble MSE: {stacking_mse:,.0f}")
    print(f"Improvement vs Best: {improvement:,.0f} ({improvement_pct:.2f}%)")
    
    if improvement > 0:
        print("SUCCESS: Stacking improves performance!")
    else:
        print("No improvement with stacking")
    
    return stacking_mse, improvement > 0

def main():
    """Main execution."""
    print("ENSEMBLE LEARNING - DEMONSTRATION")
    print("=" * 50)
    
    # Generate data
    df = generate_data()
    
    # Prepare data with diverse preprocessing
    data_dict = prepare_data(df)
    
    # Train base models
    predictions, base_mse, best_mse, y_val = train_base_models(data_dict)
    
    # Extract training data for bagging/stacking
    X_train, X_val = data_dict['standard']
    y_train = data_dict['y_train']
    
    # Ensemble methods
    results = []
    
    # Blending
    blend_mse, blend_success = blending_example(predictions, y_val, best_mse)
    results.append(('Blending', blend_mse, blend_success))
    
    # Bagging
    bag_mse, bag_success = bagging_example(X_train, X_val, y_train, y_val, best_mse)
    results.append(('Bagging', bag_mse, bag_success))
    
    # Stacking
    stack_mse, stack_success = stacking_example(X_train, X_val, y_train, y_val, best_mse)
    results.append(('Stacking', stack_mse, stack_success))
    
    # Summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"{'Method':<15} {'MSE':<15} {'Status':<10}")
    print("-" * 40)
    print(f"{'Best Single':<15} {best_mse:<15,.0f} {'Baseline':<10}")
    
    for method, mse, success in results:
        status = "PASS" if success else "FAIL"
        print(f"{method:<15} {mse:<15,.0f} {status:<10}")
    
    print("\n" + "="*50)
    print("EXECUTION COMPLETE!")
    print("="*50)

if __name__ == "__main__":
    main()
