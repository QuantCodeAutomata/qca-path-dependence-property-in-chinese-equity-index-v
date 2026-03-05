"""
Experiment 1: Path-Dependence Property in Chinese Equity-Index Volatility
Tests PD model vs non-PD null model (Table 1 / Figure 2)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple
from scipy.optimize import minimize
import os

from src.pd_features import PathDependentFeatures


class Experiment1:
    """Test path-dependence property: PD model vs non-PD null."""
    
    def __init__(self, results_dir: str = 'results'):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
    
    def fit_pd_model(
        self,
        rv: pd.Series,
        prices: pd.Series,
        n_random_starts: int = 10
    ) -> Dict:
        """
        Fit PD model: RV_t = beta_0 + beta_1 * R_{1,t} + beta_2 * R_{2,t} + epsilon_t
        
        Jointly estimates (beta_0, beta_1, beta_2, lambda_1, lambda_2) by NLS.
        """
        lambda_1_opt, lambda_2_opt, beta_coeffs, opt_info = \
            PathDependentFeatures.estimate_lambda_nls(
                rv, prices,
                initial_lambda_1=0.1,
                initial_lambda_2=0.1,
                n_random_starts=n_random_starts
            )
        
        # Compute final R1 and R2 with optimized lambdas
        r1 = PathDependentFeatures.compute_r1_feature(prices, lambda_1_opt)
        r2 = PathDependentFeatures.compute_r2_feature(prices, lambda_2_opt)
        
        # Align data
        common_idx = rv.dropna().index.intersection(r1.dropna().index).intersection(r2.dropna().index)
        
        y = rv.loc[common_idx].values
        x1 = r1.loc[common_idx].values
        x2 = r2.loc[common_idx].values
        
        # Fitted values
        y_pred = beta_coeffs[0] + beta_coeffs[1] * x1 + beta_coeffs[2] * x2
        
        # Residuals
        residuals = y - y_pred
        
        # Statistics
        n = len(y)
        k = 5  # Number of parameters
        rss = np.sum(residuals**2)
        tss = np.sum((y - y.mean())**2)
        adj_r_squared = 1 - (rss / (n - k)) / (tss / (n - 1))
        
        return {
            'lambda_1': lambda_1_opt,
            'lambda_2': lambda_2_opt,
            'beta': beta_coeffs,
            'fitted': pd.Series(y_pred, index=common_idx),
            'residuals': pd.Series(residuals, index=common_idx),
            'adj_r_squared': adj_r_squared,
            'n_obs': n,
            'rss': rss,
            'tss': tss
        }
    
    def fit_non_pd_model(
        self,
        rv: pd.Series,
        prices: pd.Series
    ) -> Dict:
        """
        Fit non-PD null model: RV_t = beta_0 + beta_1 * r_t + beta_2 * r_t^2 + epsilon_t
        
        where r_t = (S_t - S_{t-1}) / S_{t-1} is daily simple return.
        """
        # Compute daily simple returns
        daily_returns = prices.pct_change()
        
        # Align data
        common_idx = rv.dropna().index.intersection(daily_returns.dropna().index)
        
        y = rv.loc[common_idx].values
        r = daily_returns.loc[common_idx].values
        r_squared = r ** 2
        
        # OLS estimation
        X = np.column_stack([np.ones(len(y)), r, r_squared])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        
        # Fitted values
        y_pred = X.dot(beta)
        
        # Residuals
        residuals = y - y_pred
        
        # Statistics
        n = len(y)
        k = 3  # Number of parameters
        rss = np.sum(residuals**2)
        tss = np.sum((y - y.mean())**2)
        adj_r_squared = 1 - (rss / (n - k)) / (tss / (n - 1))
        
        return {
            'beta': beta,
            'fitted': pd.Series(y_pred, index=common_idx),
            'residuals': pd.Series(residuals, index=common_idx),
            'adj_r_squared': adj_r_squared,
            'n_obs': n,
            'rss': rss,
            'tss': tss
        }
    
    def compute_cumulative_mse_difference(
        self,
        rv: pd.Series,
        pd_fitted: pd.Series,
        non_pd_fitted: pd.Series
    ) -> pd.Series:
        """
        Compute cumulative MSE difference over time.
        
        CumMSE_diff(T) = sum_{t=1}^{T} [MSE_{null,t} - MSE_{PD,t}]
        
        Positive values indicate PD model dominates.
        """
        common_idx = rv.index.intersection(pd_fitted.index).intersection(non_pd_fitted.index)
        
        rv_aligned = rv.loc[common_idx]
        pd_fitted_aligned = pd_fitted.loc[common_idx]
        non_pd_fitted_aligned = non_pd_fitted.loc[common_idx]
        
        # Pointwise squared errors
        mse_pd = (rv_aligned - pd_fitted_aligned) ** 2
        mse_non_pd = (rv_aligned - non_pd_fitted_aligned) ** 2
        
        # Difference
        mse_diff = mse_non_pd - mse_pd
        
        # Cumulative sum
        cum_mse_diff = mse_diff.cumsum()
        
        return cum_mse_diff
    
    def run_experiment(
        self,
        ticker: str,
        rv: pd.Series,
        prices: pd.Series
    ) -> Dict:
        """Run Experiment 1 for a single index."""
        print(f"\n{'='*60}")
        print(f"Experiment 1: {ticker}")
        print(f"{'='*60}")
        
        # Fit PD model
        print("Fitting PD model...")
        pd_results = self.fit_pd_model(rv, prices)
        
        print(f"  Lambda_1: {pd_results['lambda_1']:.6f}")
        print(f"  Lambda_2: {pd_results['lambda_2']:.6f}")
        print(f"  Beta: {pd_results['beta']}")
        print(f"  Adjusted R-squared: {pd_results['adj_r_squared']:.4f}")
        
        # Fit non-PD model
        print("\nFitting non-PD null model...")
        non_pd_results = self.fit_non_pd_model(rv, prices)
        
        print(f"  Beta: {non_pd_results['beta']}")
        print(f"  Adjusted R-squared: {non_pd_results['adj_r_squared']:.4f}")
        
        # Compute cumulative MSE difference
        cum_mse_diff = self.compute_cumulative_mse_difference(
            rv,
            pd_results['fitted'],
            non_pd_results['fitted']
        )
        
        # Plot cumulative MSE difference (Figure 2 style)
        self.plot_cumulative_mse(ticker, cum_mse_diff)
        
        return {
            'ticker': ticker,
            'pd_model': pd_results,
            'non_pd_model': non_pd_results,
            'cum_mse_diff': cum_mse_diff
        }
    
    def plot_cumulative_mse(self, ticker: str, cum_mse_diff: pd.Series):
        """Plot cumulative MSE difference over time (Figure 2 style)."""
        plt.figure(figsize=(10, 6))
        plt.plot(cum_mse_diff.values, linewidth=2)
        plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        plt.title(f'Cumulative MSE Difference: {ticker}', fontsize=14, fontweight='bold')
        plt.xlabel('Trading Days', fontsize=12)
        plt.ylabel('Cumulative MSE (Null - PD)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = os.path.join(self.results_dir, f'exp1_cumulative_mse_{ticker}.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\nPlot saved: {filename}")
    
    def create_summary_table(self, all_results: Dict[str, Dict]) -> pd.DataFrame:
        """Create Table 1 style summary for all indices."""
        rows = []
        
        for ticker, results in all_results.items():
            pd_model = results['pd_model']
            non_pd_model = results['non_pd_model']
            
            rows.append({
                'Index': ticker,
                'lambda_1': pd_model['lambda_1'],
                'lambda_2': pd_model['lambda_2'],
                'beta_0_PD': pd_model['beta'][0],
                'beta_1_PD': pd_model['beta'][1],
                'beta_2_PD': pd_model['beta'][2],
                'adj_R2_PD': pd_model['adj_r_squared'],
                'beta_0_null': non_pd_model['beta'][0],
                'beta_1_null': non_pd_model['beta'][1],
                'beta_2_null': non_pd_model['beta'][2],
                'adj_R2_null': non_pd_model['adj_r_squared'],
                'R2_improvement': pd_model['adj_r_squared'] - non_pd_model['adj_r_squared']
            })
        
        df = pd.DataFrame(rows)
        
        return df
    
    def save_results(self, all_results: Dict[str, Dict]):
        """Save experiment results."""
        # Create summary table
        summary_table = self.create_summary_table(all_results)
        
        # Save to CSV
        csv_file = os.path.join(self.results_dir, 'exp1_table1_summary.csv')
        summary_table.to_csv(csv_file, index=False, float_format='%.6f')
        print(f"\nSummary table saved: {csv_file}")
        
        # Pretty print table
        print("\n" + "="*100)
        print("TABLE 1: Path-Dependence Property Test Results")
        print("="*100)
        print(summary_table.to_string(index=False))
        print("="*100)
