"""
Realized volatility measures: RV, RBV, RTQ, CJ, CV, RS, REX, REQ.
Implements exact formulas from the paper methodology.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Tuple
import warnings


class RealizedMeasures:
    """
    Compute realized volatility measures and decompositions.
    All formulas follow the paper methodology exactly.
    """
    
    @staticmethod
    def compute_rv(returns: pd.Series) -> float:
        """
        Compute realized volatility: RV_t = sum_{i=1}^{n} r_{t,i}^2
        
        Parameters
        ----------
        returns : pd.Series
            Intraday log returns for a single day
            
        Returns
        -------
        float
            Realized volatility
        """
        returns_clean = returns.dropna()
        return (returns_clean ** 2).sum()
    
    @staticmethod
    def compute_rbv(returns: pd.Series) -> float:
        """
        Compute realized bipower variation.
        
        RBV_t = (n / (mu_1^2 * (n-1))) * sum_{i=2}^{n} |r_{t,i-1}| * |r_{t,i}|
        where mu_1 = sqrt(2/pi)
        
        Parameters
        ----------
        returns : pd.Series
            Intraday log returns for a single day
            
        Returns
        -------
        float
            Realized bipower variation
        """
        returns_clean = returns.dropna()
        n = len(returns_clean)
        
        if n < 2:
            return np.nan
        
        mu_1 = np.sqrt(2 / np.pi)
        
        # Compute |r_{t,i-1}| * |r_{t,i}|
        abs_returns = np.abs(returns_clean.values)
        products = abs_returns[:-1] * abs_returns[1:]
        
        rbv = (n / (mu_1**2 * (n - 1))) * products.sum()
        
        return rbv
    
    @staticmethod
    def compute_rtq(returns: pd.Series) -> float:
        """
        Compute realized tripower quarticity.
        
        RTQ_t = (n^2 / (mu_{4/3}^3 * (n-4))) * sum_{k=5}^{n} |r_{t,k-4}|^{4/3} * |r_{t,k-2}|^{4/3} * |r_{t,k}|^{4/3}
        where mu_{4/3} = 2^{2/3} * Gamma(7/6) / Gamma(1/2)
        
        Parameters
        ----------
        returns : pd.Series
            Intraday log returns for a single day
            
        Returns
        -------
        float
            Realized tripower quarticity
        """
        returns_clean = returns.dropna()
        n = len(returns_clean)
        
        if n < 5:
            return np.nan
        
        # Compute mu_{4/3}
        from scipy.special import gamma
        mu_4_3 = 2**(2/3) * gamma(7/6) / gamma(1/2)
        
        # Compute tripower products
        abs_returns = np.abs(returns_clean.values)
        
        # |r_{t,k-4}|^{4/3} * |r_{t,k-2}|^{4/3} * |r_{t,k}|^{4/3}
        products = (abs_returns[:-4]**(4/3)) * (abs_returns[2:-2]**(4/3)) * (abs_returns[4:]**(4/3))
        
        rtq = (n**2 / (mu_4_3**3 * (n - 4))) * products.sum()
        
        return rtq
    
    @staticmethod
    def compute_jump_components(
        returns: pd.Series,
        alpha: float = 0.05
    ) -> Tuple[float, float, float]:
        """
        Compute continuous and jump components using Barndorff-Nielsen-Shephard test.
        
        Z_t = (sqrt(n) * (RV_t - RBV_t) / RV_t) / sqrt((mu_1^{-4} + 2*mu_1^{-2} - 5) * max(1, RTQ_t / RBV_t^2))
        
        If Z_t > Phi^{-1}(1-alpha), then:
            CJ_t = max(RV_t - RBV_t, 0)
        else:
            CJ_t = 0
        
        CV_t = RV_t - CJ_t
        
        Parameters
        ----------
        returns : pd.Series
            Intraday log returns for a single day
        alpha : float
            Significance level for jump test (default: 0.05)
            
        Returns
        -------
        tuple
            (CJ_t, CV_t, Z_t) - jump component, continuous component, test statistic
        """
        returns_clean = returns.dropna()
        n = len(returns_clean)
        
        if n < 5:
            return np.nan, np.nan, np.nan
        
        rv = RealizedMeasures.compute_rv(returns)
        rbv = RealizedMeasures.compute_rbv(returns)
        rtq = RealizedMeasures.compute_rtq(returns)
        
        if rv == 0 or rbv == 0:
            return 0.0, rv, 0.0
        
        mu_1 = np.sqrt(2 / np.pi)
        
        # Compute test statistic
        numerator = np.sqrt(n) * (rv - rbv) / rv
        variance_part = (mu_1**(-4) + 2 * mu_1**(-2) - 5) * max(1.0, rtq / rbv**2)
        denominator = np.sqrt(variance_part)
        
        z_stat = numerator / denominator if denominator > 0 else 0.0
        
        # Critical value
        phi_critical = stats.norm.ppf(1 - alpha)  # 1.645 for alpha=0.05
        
        # Jump component
        if z_stat > phi_critical:
            cj = max(rv - rbv, 0.0)
        else:
            cj = 0.0
        
        cv = rv - cj
        
        return cj, cv, z_stat
    
    @staticmethod
    def compute_realized_semivariances(returns: pd.Series) -> Tuple[float, float]:
        """
        Compute realized semivariances.
        
        RS_t^- = sum_{i=1}^{n} r_{t,i}^2 * I(r_{t,i} < 0)
        RS_t^+ = sum_{i=1}^{n} r_{t,i}^2 * I(r_{t,i} > 0)
        
        Parameters
        ----------
        returns : pd.Series
            Intraday log returns for a single day
            
        Returns
        -------
        tuple
            (RS_minus, RS_plus)
        """
        returns_clean = returns.dropna()
        
        rs_minus = (returns_clean[returns_clean < 0]**2).sum()
        rs_plus = (returns_clean[returns_clean > 0]**2).sum()
        
        return rs_minus, rs_plus
    
    @staticmethod
    def compute_rex_components(
        returns: pd.Series,
        sigma_t: float
    ) -> Tuple[float, float, float]:
        """
        Compute REX decomposition using Gaussian thresholds.
        
        r_t^- = Phi^{-1}(0.05) * sigma_t = -1.645 * sigma_t
        r_t^+ = Phi^{-1}(0.95) * sigma_t = 1.645 * sigma_t
        
        REX_t^- = sum r_{t,i}^2 * I(r_{t,i} <= r_t^-)
        REX_t^+ = sum r_{t,i}^2 * I(r_{t,i} >= r_t^+)
        REX_t^m = sum r_{t,i}^2 * I(r_t^- < r_{t,i} < r_t^+)
        
        Parameters
        ----------
        returns : pd.Series
            Intraday log returns for a single day
        sigma_t : float
            Daily volatility scale (typically sqrt(RBV_t))
            
        Returns
        -------
        tuple
            (REX_minus, REX_plus, REX_middle)
        """
        returns_clean = returns.dropna()
        
        # Gaussian thresholds
        r_minus = stats.norm.ppf(0.05) * sigma_t  # -1.645 * sigma_t
        r_plus = stats.norm.ppf(0.95) * sigma_t   # 1.645 * sigma_t
        
        # Decompose
        rex_minus = (returns_clean[returns_clean <= r_minus]**2).sum()
        rex_plus = (returns_clean[returns_clean >= r_plus]**2).sum()
        rex_middle = (returns_clean[(returns_clean > r_minus) & (returns_clean < r_plus)]**2).sum()
        
        return rex_minus, rex_plus, rex_middle
    
    @staticmethod
    def compute_req_components(returns: pd.Series) -> Tuple[float, float, float]:
        """
        Compute REQ decomposition using empirical quantiles.
        
        Q_t_05 = 5th percentile of {r_{t,1}, ..., r_{t,n}}
        Q_t_95 = 95th percentile of {r_{t,1}, ..., r_{t,n}}
        
        REQ_t^- = sum r_{t,i}^2 * I(r_{t,i} <= Q_t_05)
        REQ_t^+ = sum r_{t,i}^2 * I(r_{t,i} >= Q_t_95)
        REQ_t^m = sum r_{t,i}^2 * I(Q_t_05 < r_{t,i} < Q_t_95)
        
        Parameters
        ----------
        returns : pd.Series
            Intraday log returns for a single day
            
        Returns
        -------
        tuple
            (REQ_minus, REQ_plus, REQ_middle)
        """
        returns_clean = returns.dropna()
        
        # Empirical quantiles
        q_05 = returns_clean.quantile(0.05)
        q_95 = returns_clean.quantile(0.95)
        
        # Decompose
        req_minus = (returns_clean[returns_clean <= q_05]**2).sum()
        req_plus = (returns_clean[returns_clean >= q_95]**2).sum()
        req_middle = (returns_clean[(returns_clean > q_05) & (returns_clean < q_95)]**2).sum()
        
        return req_minus, req_plus, req_middle
    
    @classmethod
    def compute_all_daily_measures(
        cls,
        intraday_data: pd.DataFrame,
        alpha: float = 0.05
    ) -> pd.DataFrame:
        """
        Compute all realized measures for each trading day.
        
        Parameters
        ----------
        intraday_data : pd.DataFrame
            Intraday data with 'log_return' and 'date' columns
        alpha : float
            Significance level for jump test
            
        Returns
        -------
        pd.DataFrame
            Daily measures with columns: RV, RBV, RTQ, CJ, CV, Z_stat,
            RS_minus, RS_plus, REX_minus, REX_plus, REX_middle,
            REQ_minus, REQ_plus, REQ_middle
        """
        results = []
        
        grouped = intraday_data.groupby('date')['log_return']
        
        for date, returns in grouped:
            returns_clean = returns.dropna()
            
            if len(returns_clean) < 5:
                continue
            
            # Basic measures
            rv = cls.compute_rv(returns)
            rbv = cls.compute_rbv(returns)
            rtq = cls.compute_rtq(returns)
            
            # Jump components
            cj, cv, z_stat = cls.compute_jump_components(returns, alpha=alpha)
            
            # Semivariances
            rs_minus, rs_plus = cls.compute_realized_semivariances(returns)
            
            # REX components (use sqrt(RBV) as sigma_t)
            sigma_t = np.sqrt(rbv) if rbv > 0 else 0.0
            rex_minus, rex_plus, rex_middle = cls.compute_rex_components(returns, sigma_t)
            
            # REQ components (empirical quantiles)
            req_minus, req_plus, req_middle = cls.compute_req_components(returns)
            
            results.append({
                'date': pd.Timestamp(date),
                'RV': rv,
                'RBV': rbv,
                'RTQ': rtq,
                'CJ': cj,
                'CV': cv,
                'Z_stat': z_stat,
                'RS_minus': rs_minus,
                'RS_plus': rs_plus,
                'REX_minus': rex_minus,
                'REX_plus': rex_plus,
                'REX_middle': rex_middle,
                'REQ_minus': req_minus,
                'REQ_plus': req_plus,
                'REQ_middle': req_middle,
            })
        
        df = pd.DataFrame(results)
        df = df.set_index('date')
        
        # Verification: CV + CJ should equal RV
        df['CV_CJ_sum'] = df['CV'] + df['CJ']
        diff = (df['CV_CJ_sum'] - df['RV']).abs()
        if diff.max() > 1e-10:
            warnings.warn(f"CV + CJ != RV for some dates. Max difference: {diff.max()}")
        
        # Verification: RS_plus + RS_minus should approximately equal RV
        df['RS_sum'] = df['RS_plus'] + df['RS_minus']
        
        # Verification: REX components should sum to RV
        df['REX_sum'] = df['REX_minus'] + df['REX_plus'] + df['REX_middle']
        
        # Verification: REQ components should sum to RV
        df['REQ_sum'] = df['REQ_minus'] + df['REQ_plus'] + df['REQ_middle']
        
        return df
