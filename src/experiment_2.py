"""
Experiment 2: PD Components M1-M5 Comparison
Tests which PD feature best reduces residual autocorrelation (Table 2 / Figure 5)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict
from scipy.optimize import minimize
from statsmodels.tsa.stattools import acf
import os

from src.pd_features import PathDependentFeatures


class Experiment2:
    """Compare five simple PD models M1-M5."""
    
    def __init__(self, results_dir: str = 'results'):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
    
    def fit_model(
        self,
        model_name: str,
        rv: pd.Series,
        prices: pd.Series,
        train_idx: pd.Index,
        test_idx: pd.Index,
        r1_bar_train: float = None
    ) -> Dict:
        """
        Fit one of the five models M1-M5.
        
        M1: RV_t = beta_0 + beta_1 * R_{1,t} + beta_2 * sqrt(R_{2,t}) + epsilon_t
        M2: RV_t = beta_0 + beta_1 * R_{1,t} + beta_2 * R_{2,t} + epsilon_t
        M3: RV_t = beta_0 + beta_1 * R_{1,t} + epsilon_t
        M4: RV_t = beta_0 + beta_1 * |R_{1,t} - bar_R_{1,t}| + epsilon_t
        M5: RV_t = beta_0 + beta_1 * R_{1,t}^2 + epsilon_t
        """
        
        def objective(params):
            lambda_1 = params[0] if model_name in ['M1', 'M2', 'M3', 'M4', 'M5'] else 0.1
            lambda_2 = params[1] if model_name in ['M1', 'M2'] else 0.1
            
            # Compute features
            r1 = PathDependentFeatures.compute_r1_feature(prices, lambda_1)
            r2 = PathDependentFeatures.compute_r2_feature(prices, lambda_2) if model_name in ['M1', 'M2'] else None
            
            # Get training data
            common_idx = train_idx.intersection(r1.dropna().index)
            if r2 is not None:
                common_idx = common_idx.intersection(r2.dropna().index)
            
            if len(common_idx) < 10:
                return 1e10
            
            y_train = rv.loc[common_idx].values
            r1_train = r1.loc[common_idx].values
            
            # Build design matrix based on model
            if model_name == 'M1':
                r2_train = r2.loc[common_idx].values
                X = np.column_stack([np.ones(len(y_train)), r1_train, np.sqrt(np.maximum(r2_train, 0))])
            elif model_name == 'M2':
                r2_train = r2.loc[common_idx].values
                X = np.column_stack([np.ones(len(y_train)), r1_train, r2_train])
            elif model_name == 'M3':
                X = np.column_stack([np.ones(len(y_train)), r1_train])
            elif model_name == 'M4':
                X = np.column_stack([np.ones(len(y_train)), np.abs(r1_train - r1_bar_train)])
            elif model_name == 'M5':
                X = np.column_stack([np.ones(len(y_train)), r1_train**2])
            
            # OLS
            beta = np.linalg.lstsq(X, y_train, rcond=None)[0]
            y_pred = X.dot(beta)
            ssr = np.sum((y_train - y_pred)**2)
            
            return ssr
        
        # Optimize
        if model_name in ['M1', 'M2']:
            x0 = [0.1, 0.1]
            bounds = [(1e-6, 1.0), (1e-6, 1.0)]
        else:
            x0 = [0.1]
            bounds = [(1e-6, 1.0)]
        
        result = minimize(objective, x0, method='L-BFGS-B', bounds=bounds)
        
        # Extract optimized parameters
        if model_name in ['M1', 'M2']:
            lambda_1_opt, lambda_2_opt = result.x
        else:
            lambda_1_opt = result.x[0]
            lambda_2_opt = None
        
        # Compute final features
        r1 = PathDependentFeatures.compute_r1_feature(prices, lambda_1_opt)
        r2 = PathDependentFeatures.compute_r2_feature(prices, lambda_2_opt) if lambda_2_opt else None
        
        # Training evaluation
        train_common = train_idx.intersection(r1.dropna().index)
        if r2 is not None:
            train_common = train_common.intersection(r2.dropna().index)
        
        y_train = rv.loc[train_common].values
        r1_train = r1.loc[train_common].values
        
        if model_name == 'M1':
            r2_train = r2.loc[train_common].values
            X_train = np.column_stack([np.ones(len(y_train)), r1_train, np.sqrt(np.maximum(r2_train, 0))])
        elif model_name == 'M2':
            r2_train = r2.loc[train_common].values
            X_train = np.column_stack([np.ones(len(y_train)), r1_train, r2_train])
        elif model_name == 'M3':
            X_train = np.column_stack([np.ones(len(y_train)), r1_train])
        elif model_name == 'M4':
            X_train = np.column_stack([np.ones(len(y_train)), np.abs(r1_train - r1_bar_train)])
        elif model_name == 'M5':
            X_train = np.column_stack([np.ones(len(y_train)), r1_train**2])
        
        beta = np.linalg.lstsq(X_train, y_train, rcond=None)[0]
        y_train_pred = X_train.dot(beta)
        residuals_train = y_train - y_train_pred
        
        rss_train = np.sum(residuals_train**2)
        tss_train = np.sum((y_train - y_train.mean())**2)
        r2_train = 1 - rss_train / tss_train
        rmse_train = np.sqrt(np.mean(residuals_train**2))
        
        # Test evaluation
        test_common = test_idx.intersection(r1.dropna().index)
        if r2 is not None:
            test_common = test_common.intersection(r2.dropna().index)
        
        y_test = rv.loc[test_common].values
        r1_test = r1.loc[test_common].values
        
        if model_name == 'M1':
            r2_test = r2.loc[test_common].values
            X_test = np.column_stack([np.ones(len(y_test)), r1_test, np.sqrt(np.maximum(r2_test, 0))])
        elif model_name == 'M2':
            r2_test = r2.loc[test_common].values
            X_test = np.column_stack([np.ones(len(y_test)), r1_test, r2_test])
        elif model_name == 'M3':
            X_test = np.column_stack([np.ones(len(y_test)), r1_test])
        elif model_name == 'M4':
            X_test = np.column_stack([np.ones(len(y_test)), np.abs(r1_test - r1_bar_train)])
        elif model_name == 'M5':
            X_test = np.column_stack([np.ones(len(y_test)), r1_test**2])
        
        y_test_pred = X_test.dot(beta)
        residuals_test = y_test - y_test_pred
        
        rss_test = np.sum(residuals_test**2)
        tss_test = np.sum((y_test - y_test.mean())**2)
        r2_test = 1 - rss_test / tss_test
        rmse_test = np.sqrt(np.mean(residuals_test**2))
        
        # Residual ACF
        acf_values = acf(residuals_train, nlags=500, fft=True)
        
        return {
            'model_name': model_name,
            'lambda_1': lambda_1_opt,
            'lambda_2': lambda_2_opt,
            'beta': beta,
            'train_r2': r2_train,
            'train_rmse': rmse_train,
            'test_r2': r2_test,
            'test_rmse': rmse_test,
            'residuals_train': residuals_train,
            'acf': acf_values
        }
    
    def run_experiment(
        self,
        ticker: str,
        rv: pd.Series,
        prices: pd.Series,
        train_fraction: float = 0.8
    ) -> Dict:
        """Run Experiment 2 for a single index."""
        print(f"\n{'='*60}")
        print(f"Experiment 2: {ticker}")
        print(f"{'='*60}")
        
        # Train/test split
        n = len(rv)
        train_size = int(n * train_fraction)
        train_idx = rv.index[:train_size]
        test_idx = rv.index[train_size:]
        
        print(f"Training period: {train_idx[0]} to {train_idx[-1]} ({len(train_idx)} days)")
        print(f"Test period: {test_idx[0]} to {test_idx[-1]} ({len(test_idx)} days)")
        
        # Compute R1 bar for M4
        r1_temp = PathDependentFeatures.compute_r1_feature(prices, 0.1)
        r1_bar_train = r1_temp.loc[train_idx].mean()
        
        # Fit all five models
        models = ['M1', 'M2', 'M3', 'M4', 'M5']
        results = {}
        
        for model_name in models:
            print(f"\nFitting {model_name}...")
            results[model_name] = self.fit_model(
                model_name, rv, prices, train_idx, test_idx, r1_bar_train
            )
            print(f"  Train R²: {results[model_name]['train_r2']:.4f}")
            print(f"  Test R²: {results[model_name]['test_r2']:.4f}")
        
        # Plot residual ACF (Figure 5 style)
        self.plot_residual_acf(ticker, results)
        
        return {
            'ticker': ticker,
            'models': results
        }
    
    def plot_residual_acf(self, ticker: str, results: Dict):
        """Plot residual ACF for all models (Figure 5 style)."""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, (model_name, result) in enumerate(results.items()):
            ax = axes[idx]
            acf_vals = result['acf']
            lags = np.arange(len(acf_vals))
            
            ax.plot(lags, acf_vals, linewidth=1.5)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            
            # Confidence bands
            n = len(result['residuals_train'])
            conf_band = 1.96 / np.sqrt(n)
            ax.axhline(y=conf_band, color='red', linestyle='--', alpha=0.5)
            ax.axhline(y=-conf_band, color='red', linestyle='--', alpha=0.5)
            
            ax.set_title(f'{model_name}', fontweight='bold')
            ax.set_xlabel('Lag')
            ax.set_ylabel('ACF')
            ax.grid(True, alpha=0.3)
        
        # Hide extra subplot
        axes[-1].axis('off')
        
        plt.suptitle(f'Residual Autocorrelation: {ticker}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        filename = os.path.join(self.results_dir, f'exp2_residual_acf_{ticker}.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\nACF plot saved: {filename}")
