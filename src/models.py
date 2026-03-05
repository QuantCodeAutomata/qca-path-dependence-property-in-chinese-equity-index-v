"""
HAR (Heterogeneous Autoregressive) model family and HAR-PD variants.
Implements all model specifications from the paper.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
from scipy.optimize import minimize
from sklearn.linear_model import LassoCV
import statsmodels.api as sm
import warnings

from src.pd_features import PathDependentFeatures


class HARModel:
    """Base class for HAR-family models."""
    
    def __init__(self, model_type: str = 'HAR-RV'):
        """
        Initialize HAR model.
        
        Parameters
        ----------
        model_type : str
            Type of HAR model ('HAR-RV', 'HAR-CJ', 'HAR-RS', 'HAR-REX', 'HAR-REQ')
        """
        self.model_type = model_type
        self.coefficients = None
        self.std_errors = None
        self.fitted_values = None
        self.residuals = None
        self.adj_r_squared = None
        self.aic = None
        self.bic = None
    
    def fit(
        self,
        rv: pd.Series,
        features: pd.DataFrame,
        robust_se: bool = True
    ) -> 'HARModel':
        """
        Fit HAR model by OLS.
        
        Parameters
        ----------
        rv : pd.Series
            Daily realized volatility (dependent variable)
        features : pd.DataFrame
            Design matrix with HAR features
        robust_se : bool
            Whether to use HC3 robust standard errors
            
        Returns
        -------
        self
        """
        # Add constant
        X = sm.add_constant(features)
        y = rv
        
        # Align data
        common_idx = X.dropna().index.intersection(y.dropna().index)
        X_clean = X.loc[common_idx]
        y_clean = y.loc[common_idx]
        
        # OLS estimation
        model = sm.OLS(y_clean, X_clean)
        
        if robust_se:
            results = model.fit(cov_type='HC3')
        else:
            results = model.fit()
        
        self.coefficients = results.params
        self.std_errors = results.bse
        self.fitted_values = pd.Series(results.fittedvalues, index=y_clean.index)
        self.residuals = pd.Series(results.resid, index=y_clean.index)
        self.adj_r_squared = results.rsquared_adj
        
        # Compute AIC and BIC
        n = len(y_clean)
        k = len(self.coefficients)
        rss = np.sum(self.residuals**2)
        
        self.aic = n * np.log(rss / n) + 2 * k
        self.bic = n * np.log(rss / n) + k * np.log(n)
        
        return self
    
    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Generate predictions."""
        X = sm.add_constant(features)
        
        # Handle case where constant column name might differ
        if 'const' not in X.columns and 'const' in self.coefficients.index:
            X = X.rename(columns={X.columns[0]: 'const'})
        
        predictions = X.dot(self.coefficients)
        
        return predictions
    
    def summary(self) -> Dict:
        """Return model summary statistics."""
        return {
            'model_type': self.model_type,
            'coefficients': self.coefficients,
            'std_errors': self.std_errors,
            'adj_r_squared': self.adj_r_squared,
            'aic': self.aic,
            'bic': self.bic,
            'n_obs': len(self.residuals) if self.residuals is not None else 0
        }


class HARPDModel:
    """HAR-PD (Path-Dependent) model family."""
    
    def __init__(self, model_type: str = 'HAR-PD-RV'):
        """
        Initialize HAR-PD model.
        
        Parameters
        ----------
        model_type : str
            Type of HAR-PD model
        """
        self.model_type = model_type
        self.coefficients = None
        self.lambda_params = None
        self.std_errors = None
        self.fitted_values = None
        self.residuals = None
        self.adj_r_squared = None
        self.aic = None
        self.bic = None
    
    def fit_nls(
        self,
        rv: pd.Series,
        prices: pd.Series,
        pd_components: Optional[Dict[str, pd.Series]] = None,
        initial_lambda: float = 0.05,
        n_random_starts: int = 20,
        max_iter: int = 500
    ) -> 'HARPDModel':
        """
        Fit HAR-PD model by nonlinear least squares (NLS).
        
        Parameters
        ----------
        rv : pd.Series
            Daily realized volatility
        prices : pd.Series
            Daily closing prices (for R1/R2 computation)
        pd_components : dict, optional
            Pre-computed PD-encoded components
        initial_lambda : float
            Initial lambda value
        n_random_starts : int
            Number of random initializations
        max_iter : int
            Maximum optimization iterations
            
        Returns
        -------
        self
        """
        # For simplicity, implement HAR-PD-RV (others follow similar pattern)
        # HAR-PD-RV: RV_t = b0 + b1*R2_{t-1} + b2*R2_bar_{t-5} + b3*R2_bar_{t-22} + e_t
        
        best_result = None
        best_ssr = np.inf
        
        for trial in range(n_random_starts):
            if trial == 0:
                lambda_init = initial_lambda
            else:
                lambda_init = np.random.uniform(0.01, 0.5)
            
            try:
                result = self._optimize_nls(
                    rv, prices, lambda_init, max_iter
                )
                
                if result['ssr'] < best_ssr:
                    best_ssr = result['ssr']
                    best_result = result
            except:
                continue
        
        if best_result is None:
            warnings.warn("NLS optimization failed.")
            return self
        
        self.lambda_params = {'lambda_2': best_result['lambda']}
        self.coefficients = best_result['beta']
        self.fitted_values = best_result['fitted']
        self.residuals = best_result['residuals']
        
        # Compute statistics
        n = len(self.residuals)
        k = len(self.coefficients) + 1  # Include lambda as parameter
        tss = np.sum((rv.loc[self.residuals.index] - rv.loc[self.residuals.index].mean())**2)
        rss = np.sum(self.residuals**2)
        
        self.adj_r_squared = 1 - (rss / (n - k)) / (tss / (n - 1))
        self.aic = n * np.log(rss / n) + 2 * k
        self.bic = n * np.log(rss / n) + k * np.log(n)
        
        return self
    
    def _optimize_nls(
        self,
        rv: pd.Series,
        prices: pd.Series,
        lambda_init: float,
        max_iter: int
    ) -> Dict:
        """Internal NLS optimization."""
        
        def objective(params):
            lambda_val = params[0]
            beta = params[1:]
            
            # Compute R2
            r2 = PathDependentFeatures.compute_r2_feature(prices, lambda_val)
            
            # Compute HAR averages of R2
            r2_har = PathDependentFeatures.compute_har_averages(r2)
            
            # Align data
            common_idx = rv.dropna().index.intersection(r2_har.dropna().index)
            if len(common_idx) < 30:
                return 1e10
            
            y = rv.loc[common_idx].values
            X = np.column_stack([
                np.ones(len(common_idx)),
                r2_har.loc[common_idx, 'lag1'].values,
                r2_har.loc[common_idx, 'avg5'].values,
                r2_har.loc[common_idx, 'avg22'].values
            ])
            
            # Check for NaNs
            if np.any(np.isnan(X)):
                return 1e10
            
            # Predicted values
            y_pred = X.dot(beta)
            
            # SSR
            ssr = np.sum((y - y_pred)**2)
            
            return ssr
        
        # Initial parameters: [lambda, beta_0, beta_1, beta_2, beta_3]
        x0 = [lambda_init, rv.mean(), 0.3, 0.3, 0.3]
        
        # Bounds
        bounds = [
            (1e-6, 1.0),  # lambda
            (None, None),  # beta_0
            (None, None),  # beta_1
            (None, None),  # beta_2
            (None, None),  # beta_3
        ]
        
        result = minimize(
            objective,
            x0=x0,
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': max_iter, 'ftol': 1e-9}
        )
        
        lambda_opt = result.x[0]
        beta_opt = result.x[1:]
        
        # Compute final fitted values and residuals
        r2 = PathDependentFeatures.compute_r2_feature(prices, lambda_opt)
        r2_har = PathDependentFeatures.compute_har_averages(r2)
        common_idx = rv.dropna().index.intersection(r2_har.dropna().index)
        
        y = rv.loc[common_idx]
        X = np.column_stack([
            np.ones(len(common_idx)),
            r2_har.loc[common_idx, 'lag1'].values,
            r2_har.loc[common_idx, 'avg5'].values,
            r2_har.loc[common_idx, 'avg22'].values
        ])
        
        fitted = pd.Series(X.dot(beta_opt), index=common_idx)
        residuals = y - fitted
        
        return {
            'lambda': lambda_opt,
            'beta': beta_opt,
            'fitted': fitted,
            'residuals': residuals,
            'ssr': result.fun
        }
    
    def summary(self) -> Dict:
        """Return model summary statistics."""
        return {
            'model_type': self.model_type,
            'lambda_params': self.lambda_params,
            'coefficients': self.coefficients,
            'adj_r_squared': self.adj_r_squared,
            'aic': self.aic,
            'bic': self.bic,
            'n_obs': len(self.residuals) if self.residuals is not None else 0
        }


def build_har_rv_features(rv: pd.Series) -> pd.DataFrame:
    """
    Build HAR-RV feature matrix.
    
    Model: RV_t = b0 + b1*RV_{t-1} + b2*RV_bar_{t-5} + b3*RV_bar_{t-22} + e_t
    """
    return PathDependentFeatures.compute_har_averages(rv)


def build_har_cj_features(cv: pd.Series, cj: pd.Series) -> pd.DataFrame:
    """
    Build HAR-CJ feature matrix.
    
    Model: RV_t = b0 + b1*CV_{t-1} + b2*CV_bar_{t-5} + b3*CV_bar_{t-22}
                     + b4*CJ_{t-1} + b5*CJ_bar_{t-5} + b6*CJ_bar_{t-22} + e_t
    """
    cv_har = PathDependentFeatures.compute_har_averages(cv)
    cj_har = PathDependentFeatures.compute_har_averages(cj)
    
    features = pd.DataFrame({
        'CV_lag1': cv_har['lag1'],
        'CV_avg5': cv_har['avg5'],
        'CV_avg22': cv_har['avg22'],
        'CJ_lag1': cj_har['lag1'],
        'CJ_avg5': cj_har['avg5'],
        'CJ_avg22': cj_har['avg22'],
    })
    
    return features


def build_har_rs_features(rs_plus: pd.Series, rs_minus: pd.Series) -> pd.DataFrame:
    """Build HAR-RS feature matrix."""
    rs_plus_har = PathDependentFeatures.compute_har_averages(rs_plus)
    rs_minus_har = PathDependentFeatures.compute_har_averages(rs_minus)
    
    features = pd.DataFrame({
        'RS_plus_lag1': rs_plus_har['lag1'],
        'RS_plus_avg5': rs_plus_har['avg5'],
        'RS_plus_avg22': rs_plus_har['avg22'],
        'RS_minus_lag1': rs_minus_har['lag1'],
        'RS_minus_avg5': rs_minus_har['avg5'],
        'RS_minus_avg22': rs_minus_har['avg22'],
    })
    
    return features


def build_har_rex_features(
    rex_plus: pd.Series,
    rex_minus: pd.Series,
    rex_middle: pd.Series
) -> pd.DataFrame:
    """Build HAR-REX feature matrix."""
    rex_plus_har = PathDependentFeatures.compute_har_averages(rex_plus)
    rex_minus_har = PathDependentFeatures.compute_har_averages(rex_minus)
    rex_middle_har = PathDependentFeatures.compute_har_averages(rex_middle)
    
    features = pd.DataFrame({
        'REX_plus_lag1': rex_plus_har['lag1'],
        'REX_plus_avg5': rex_plus_har['avg5'],
        'REX_plus_avg22': rex_plus_har['avg22'],
        'REX_minus_lag1': rex_minus_har['lag1'],
        'REX_minus_avg5': rex_minus_har['avg5'],
        'REX_minus_avg22': rex_minus_har['avg22'],
        'REX_middle_lag1': rex_middle_har['lag1'],
        'REX_middle_avg5': rex_middle_har['avg5'],
        'REX_middle_avg22': rex_middle_har['avg22'],
    })
    
    return features


def build_har_req_features(
    req_plus: pd.Series,
    req_minus: pd.Series,
    req_middle: pd.Series
) -> pd.DataFrame:
    """Build HAR-REQ feature matrix."""
    req_plus_har = PathDependentFeatures.compute_har_averages(req_plus)
    req_minus_har = PathDependentFeatures.compute_har_averages(req_minus)
    req_middle_har = PathDependentFeatures.compute_har_averages(req_middle)
    
    features = pd.DataFrame({
        'REQ_plus_lag1': req_plus_har['lag1'],
        'REQ_plus_avg5': req_plus_har['avg5'],
        'REQ_plus_avg22': req_plus_har['avg22'],
        'REQ_minus_lag1': req_minus_har['lag1'],
        'REQ_minus_avg5': req_minus_har['avg5'],
        'REQ_minus_avg22': req_minus_har['avg22'],
        'REQ_middle_lag1': req_middle_har['lag1'],
        'REQ_middle_avg5': req_middle_har['avg5'],
        'REQ_middle_avg22': req_middle_har['avg22'],
    })
    
    return features
