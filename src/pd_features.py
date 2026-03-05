"""
Path-dependent feature engineering.
Implements exponential kernel weighting and PD features R1, R2.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from scipy.optimize import minimize
import warnings


class PathDependentFeatures:
    """
    Compute path-dependent features using exponential kernel weighting.
    """
    
    @staticmethod
    def exponential_kernel(
        tau: np.ndarray,
        lambda_param: float,
        truncation_threshold: float = 1e-8
    ) -> np.ndarray:
        """
        Compute exponential kernel weights.
        
        K_lambda(tau) = lambda * exp(-lambda * tau) for tau > 0
        
        Parameters
        ----------
        tau : np.ndarray
            Lag values (1, 2, 3, ...)
        lambda_param : float
            Decay parameter (must be > 0)
        truncation_threshold : float
            Threshold for truncating negligible weights
            
        Returns
        -------
        np.ndarray
            Kernel weights
        """
        if lambda_param <= 0:
            raise ValueError("lambda_param must be positive")
        
        weights = lambda_param * np.exp(-lambda_param * tau)
        
        # Truncate negligible weights
        threshold = truncation_threshold * weights[0] if len(weights) > 0 else 0
        weights[weights < threshold] = 0
        
        return weights
    
    @staticmethod
    def compute_simple_returns(prices: pd.Series) -> pd.DataFrame:
        """
        Compute multi-horizon simple returns.
        
        tilde_r_{t-k} = (S_t - S_{t-k}) / S_{t-k}
        
        Parameters
        ----------
        prices : pd.Series
            Daily closing prices indexed by date
            
        Returns
        -------
        pd.DataFrame
            DataFrame where each column k contains returns from t-k to t
        """
        n = len(prices)
        returns_dict = {}
        
        for k in range(1, n):
            # Return from t-k to t
            ret = (prices - prices.shift(k)) / prices.shift(k)
            returns_dict[f'r_lag_{k}'] = ret
        
        df = pd.DataFrame(returns_dict, index=prices.index)
        
        return df
    
    @staticmethod
    def compute_r1_feature(
        prices: pd.Series,
        lambda_1: float,
        max_lags: int = 2000
    ) -> pd.Series:
        """
        Compute path-dependent trend feature R1.
        
        R_{1,t} = sum_{k=1}^{K_max} K_{lambda_1}(k) * tilde_r_{t-k}
        
        where tilde_r_{t-k} = (S_t - S_{t-k}) / S_{t-k}
        
        Parameters
        ----------
        prices : pd.Series
            Daily closing prices
        lambda_1 : float
            Decay parameter for trend
        max_lags : int
            Maximum number of lags to consider
            
        Returns
        -------
        pd.Series
            R1 feature for each date
        """
        n = len(prices)
        r1 = pd.Series(index=prices.index, dtype=float)
        
        for t_idx in range(n):
            if t_idx < 1:
                r1.iloc[t_idx] = np.nan
                continue
            
            # Determine effective max lags
            k_max = min(t_idx, max_lags)
            
            # Compute kernel weights
            lags = np.arange(1, k_max + 1)
            weights = PathDependentFeatures.exponential_kernel(lags, lambda_1)
            
            # Compute simple returns for each lag
            price_t = prices.iloc[t_idx]
            simple_returns = np.zeros(k_max)
            
            for k in range(1, k_max + 1):
                price_t_minus_k = prices.iloc[t_idx - k]
                simple_returns[k - 1] = (price_t - price_t_minus_k) / price_t_minus_k
            
            # Weighted sum
            r1.iloc[t_idx] = np.sum(weights * simple_returns)
        
        return r1
    
    @staticmethod
    def compute_r2_feature(
        prices: pd.Series,
        lambda_2: float,
        max_lags: int = 2000
    ) -> pd.Series:
        """
        Compute path-dependent volatility feature R2.
        
        R_{2,t} = sum_{k=1}^{K_max} K_{lambda_2}(k) * tilde_r_{t-k}^2
        
        Parameters
        ----------
        prices : pd.Series
            Daily closing prices
        lambda_2 : float
            Decay parameter for volatility
        max_lags : int
            Maximum number of lags to consider
            
        Returns
        -------
        pd.Series
            R2 feature for each date
        """
        n = len(prices)
        r2 = pd.Series(index=prices.index, dtype=float)
        
        for t_idx in range(n):
            if t_idx < 1:
                r2.iloc[t_idx] = np.nan
                continue
            
            # Determine effective max lags
            k_max = min(t_idx, max_lags)
            
            # Compute kernel weights
            lags = np.arange(1, k_max + 1)
            weights = PathDependentFeatures.exponential_kernel(lags, lambda_2)
            
            # Compute squared simple returns for each lag
            price_t = prices.iloc[t_idx]
            squared_returns = np.zeros(k_max)
            
            for k in range(1, k_max + 1):
                price_t_minus_k = prices.iloc[t_idx - k]
                simple_ret = (price_t - price_t_minus_k) / price_t_minus_k
                squared_returns[k - 1] = simple_ret ** 2
            
            # Weighted sum
            r2.iloc[t_idx] = np.sum(weights * squared_returns)
        
        return r2
    
    @staticmethod
    def compute_pd_encoded_component(
        component: pd.Series,
        lambda_param: float,
        max_lags: int = 2000
    ) -> pd.Series:
        """
        Compute PD-encoded version of a realized measure component.
        
        PDX_t = sum_{k=1}^{K_max} K_lambda(k) * X_{t-k}
        
        Parameters
        ----------
        component : pd.Series
            Daily component series (e.g., CJ, RS+, etc.)
        lambda_param : float
            Decay parameter
        max_lags : int
            Maximum number of lags
            
        Returns
        -------
        pd.Series
            PD-encoded component
        """
        n = len(component)
        pd_component = pd.Series(index=component.index, dtype=float)
        
        for t_idx in range(n):
            if t_idx < 1:
                pd_component.iloc[t_idx] = np.nan
                continue
            
            # Determine effective max lags
            k_max = min(t_idx, max_lags)
            
            # Compute kernel weights
            lags = np.arange(1, k_max + 1)
            weights = PathDependentFeatures.exponential_kernel(lags, lambda_param)
            
            # Get lagged values
            lagged_values = component.iloc[t_idx - k_max:t_idx].values[::-1]
            
            # Weighted sum
            pd_component.iloc[t_idx] = np.sum(weights[:k_max] * lagged_values)
        
        return pd_component
    
    @staticmethod
    def compute_har_averages(series: pd.Series) -> pd.DataFrame:
        """
        Compute HAR (Heterogeneous Autoregressive) averages.
        
        For a series X_t, compute:
        - X_{t-1}: lag 1
        - X_bar_{t-5}: average of past 5 days
        - X_bar_{t-22}: average of past 22 days
        
        Parameters
        ----------
        series : pd.Series
            Daily series
            
        Returns
        -------
        pd.DataFrame
            DataFrame with columns: lag1, avg5, avg22
        """
        df = pd.DataFrame(index=series.index)
        
        # Lag 1
        df['lag1'] = series.shift(1)
        
        # 5-day average (weekly)
        df['avg5'] = series.shift(1).rolling(window=5, min_periods=5).mean()
        
        # 22-day average (monthly)
        df['avg22'] = series.shift(1).rolling(window=22, min_periods=22).mean()
        
        return df
    
    @staticmethod
    def estimate_lambda_nls(
        rv: pd.Series,
        prices: pd.Series,
        initial_lambda_1: float = 0.1,
        initial_lambda_2: float = 0.1,
        max_iter: int = 1000,
        n_random_starts: int = 10
    ) -> Tuple[float, float, np.ndarray, dict]:
        """
        Estimate lambda parameters jointly with regression coefficients by NLS.
        
        Model: RV_t = beta_0 + beta_1 * R_{1,t} + beta_2 * R_{2,t} + epsilon_t
        
        Parameters
        ----------
        rv : pd.Series
            Daily realized volatility
        prices : pd.Series
            Daily closing prices
        initial_lambda_1 : float
            Initial value for lambda_1
        initial_lambda_2 : float
            Initial value for lambda_2
        max_iter : int
            Maximum iterations for optimization
        n_random_starts : int
            Number of random initializations
            
        Returns
        -------
        tuple
            (lambda_1, lambda_2, beta_coeffs, optimization_info)
        """
        # Align data
        common_idx = rv.index.intersection(prices.index)
        rv_aligned = rv.loc[common_idx].dropna()
        prices_aligned = prices.loc[common_idx]
        
        def objective(params):
            """NLS objective function."""
            lambda_1, lambda_2, beta_0, beta_1, beta_2 = params
            
            # Compute R1 and R2
            r1 = PathDependentFeatures.compute_r1_feature(prices_aligned, lambda_1)
            r2 = PathDependentFeatures.compute_r2_feature(prices_aligned, lambda_2)
            
            # Align with RV
            common = rv_aligned.index.intersection(r1.dropna().index).intersection(r2.dropna().index)
            
            if len(common) < 10:
                return 1e10
            
            y = rv_aligned.loc[common].values
            x1 = r1.loc[common].values
            x2 = r2.loc[common].values
            
            # Predicted values
            y_pred = beta_0 + beta_1 * x1 + beta_2 * x2
            
            # Sum of squared residuals
            ssr = np.sum((y - y_pred) ** 2)
            
            return ssr
        
        # Multiple random starts
        best_result = None
        best_ssr = np.inf
        
        for trial in range(n_random_starts):
            if trial == 0:
                # Use provided initial values
                x0 = [initial_lambda_1, initial_lambda_2, rv_aligned.mean(), 0.0, 1.0]
            else:
                # Random initialization
                x0 = [
                    np.random.uniform(0.01, 0.5),  # lambda_1
                    np.random.uniform(0.01, 0.5),  # lambda_2
                    rv_aligned.mean() * np.random.uniform(0.8, 1.2),  # beta_0
                    np.random.uniform(-1, 1),  # beta_1
                    np.random.uniform(0, 2),  # beta_2
                ]
            
            # Bounds: lambda > 0
            bounds = [
                (1e-6, 1.0),  # lambda_1
                (1e-6, 1.0),  # lambda_2
                (None, None),  # beta_0
                (None, None),  # beta_1
                (None, None),  # beta_2
            ]
            
            try:
                result = minimize(
                    objective,
                    x0=x0,
                    method='L-BFGS-B',
                    bounds=bounds,
                    options={'maxiter': max_iter, 'ftol': 1e-9}
                )
                
                if result.fun < best_ssr:
                    best_ssr = result.fun
                    best_result = result
            except:
                continue
        
        if best_result is None:
            warnings.warn("NLS optimization failed. Returning initial values.")
            return initial_lambda_1, initial_lambda_2, np.array([rv_aligned.mean(), 0.0, 1.0]), {}
        
        lambda_1_opt = best_result.x[0]
        lambda_2_opt = best_result.x[1]
        beta_coeffs = best_result.x[2:]
        
        optimization_info = {
            'success': best_result.success,
            'nit': best_result.nit,
            'fun': best_result.fun,
            'message': best_result.message
        }
        
        return lambda_1_opt, lambda_2_opt, beta_coeffs, optimization_info
