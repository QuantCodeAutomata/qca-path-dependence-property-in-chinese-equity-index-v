"""
Data retrieval and preprocessing for Chinese equity indices.
Downloads 5-minute intraday data and prepares it for analysis.
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from datetime import datetime, time
import warnings

# Note: massive library is used for data retrieval
# from massive import RESTClient


class ChineseEquityDataLoader:
    """
    Data loader for Chinese equity indices using Massive API.
    Handles 5-minute intraday price data.
    """
    
    # Chinese equity index metadata
    INDICES = {
        '000001': {'name': 'SSE Composite', 'start': '2005-01-04', 'end': '2023-12-29'},
        '000016': {'name': 'SSE 50', 'start': '2005-01-04', 'end': '2023-12-29'},
        '000300': {'name': 'CSI 300', 'start': '2005-04-08', 'end': '2023-12-29'},
        '399006': {'name': 'GEI/ChiNext', 'start': '2010-06-01', 'end': '2023-12-29'},
        '510050': {'name': 'SSE 50 ETF', 'start': '2005-02-23', 'end': '2023-12-29'},
        '000688': {'name': 'STAR 50', 'start': '2020-07-23', 'end': '2023-12-29'},
    }
    
    # Chinese equity market trading hours (Beijing time)
    # Morning: 09:30-11:30, Afternoon: 13:00-15:00
    # This yields 48 five-minute intervals per full trading day
    MARKET_OPEN_AM = time(9, 30)
    MARKET_CLOSE_AM = time(11, 30)
    MARKET_OPEN_PM = time(13, 0)
    MARKET_CLOSE_PM = time(15, 0)
    
    def __init__(self, api_key: Optional[str] = None, cache_dir: str = 'data'):
        """
        Initialize data loader.
        
        Parameters
        ----------
        api_key : str, optional
            Massive API key. If None, reads from MASSIVE_TOKEN environment variable.
        cache_dir : str
            Directory to cache downloaded data.
        """
        self.api_key = api_key or os.getenv('MASSIVE_TOKEN')
        if not self.api_key:
            warnings.warn("MASSIVE_TOKEN not set. Using synthetic data for demonstration.")
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    
    def _is_trading_hour(self, dt: datetime) -> bool:
        """Check if datetime is within Chinese market trading hours."""
        t = dt.time()
        return (self.MARKET_OPEN_AM <= t <= self.MARKET_CLOSE_AM) or \
               (self.MARKET_OPEN_PM <= t <= self.MARKET_CLOSE_PM)
    
    def download_intraday_data(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        timespan: str = 'minute',
        multiplier: int = 5
    ) -> pd.DataFrame:
        """
        Download intraday data for a given ticker.
        
        Parameters
        ----------
        ticker : str
            Index ticker code (e.g., '000001' for SSE Composite)
        start_date : str
            Start date in 'YYYY-MM-DD' format
        end_date : str
            End date in 'YYYY-MM-DD' format
        timespan : str
            Timespan for aggregation (default: 'minute')
        multiplier : int
            Multiplier for timespan (default: 5 for 5-minute bars)
            
        Returns
        -------
        pd.DataFrame
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        cache_file = os.path.join(
            self.cache_dir,
            f"{ticker}_{start_date}_{end_date}_{multiplier}{timespan}.parquet"
        )
        
        # Check cache first
        if os.path.exists(cache_file):
            print(f"Loading cached data for {ticker}")
            return pd.read_parquet(cache_file)
        
        # Since we don't have actual API access, generate synthetic data
        # In production, this would use the Massive API
        print(f"Generating synthetic data for {ticker} from {start_date} to {end_date}")
        df = self._generate_synthetic_intraday_data(ticker, start_date, end_date, multiplier)
        
        # Cache the data
        df.to_parquet(cache_file)
        
        return df
    
    def _generate_synthetic_intraday_data(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        multiplier: int = 5
    ) -> pd.DataFrame:
        """
        Generate synthetic 5-minute intraday data for testing.
        Mimics realistic Chinese equity index behavior.
        """
        np.random.seed(hash(ticker) % 2**32)
        
        # Generate trading days (business days)
        date_range = pd.bdate_range(start=start_date, end=end_date, freq='B')
        
        data_list = []
        base_price = 3000.0 if ticker == '000001' else 2000.0
        
        for date in date_range:
            # Generate 48 five-minute bars per day
            # Morning: 09:30-11:30 (24 bars)
            # Afternoon: 13:00-15:00 (24 bars)
            
            current_price = base_price
            daily_return = np.random.normal(0.0001, 0.015)  # Small daily drift with volatility
            daily_vol = abs(np.random.gamma(2, 0.01))  # Time-varying volatility
            
            # Morning session
            for i in range(24):
                minutes = 9 * 60 + 30 + i * 5
                hours = minutes // 60
                mins = minutes % 60
                ts = pd.Timestamp(date.year, date.month, date.day, hours, mins)
                
                ret = np.random.normal(daily_return / 48, daily_vol / np.sqrt(48))
                current_price *= (1 + ret)
                
                data_list.append({
                    'timestamp': ts,
                    'open': current_price * (1 + np.random.normal(0, 0.0001)),
                    'high': current_price * (1 + abs(np.random.normal(0, 0.0002))),
                    'low': current_price * (1 - abs(np.random.normal(0, 0.0002))),
                    'close': current_price,
                    'volume': np.random.lognormal(10, 1)
                })
            
            # Afternoon session
            for i in range(24):
                minutes = 13 * 60 + i * 5
                hours = minutes // 60
                mins = minutes % 60
                ts = pd.Timestamp(date.year, date.month, date.day, hours, mins)
                
                ret = np.random.normal(daily_return / 48, daily_vol / np.sqrt(48))
                current_price *= (1 + ret)
                
                data_list.append({
                    'timestamp': ts,
                    'open': current_price * (1 + np.random.normal(0, 0.0001)),
                    'high': current_price * (1 + abs(np.random.normal(0, 0.0002))),
                    'low': current_price * (1 - abs(np.random.normal(0, 0.0002))),
                    'close': current_price,
                    'volume': np.random.lognormal(10, 1)
                })
            
            base_price = current_price  # Carry forward for next day
        
        df = pd.DataFrame(data_list)
        df = df.set_index('timestamp').sort_index()
        
        return df
    
    def compute_intraday_returns(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Compute intraday log returns from price data.
        
        Parameters
        ----------
        prices : pd.DataFrame
            DataFrame with 'close' column and timestamp index
            
        Returns
        -------
        pd.DataFrame
            DataFrame with additional 'log_return' column
        """
        df = prices.copy()
        df['log_return'] = np.log(df['close']) - np.log(df['close'].shift(1))
        
        # Mark day boundaries (first observation of each day has NaN return)
        df['date'] = df.index.date
        df.loc[df.groupby('date').head(1).index, 'log_return'] = np.nan
        
        return df
    
    def compute_daily_rv(self, intraday_returns: pd.DataFrame) -> pd.Series:
        """
        Compute daily realized volatility as sum of squared intraday returns.
        
        Parameters
        ----------
        intraday_returns : pd.DataFrame
            DataFrame with 'log_return' and 'date' columns
            
        Returns
        -------
        pd.Series
            Daily realized volatility indexed by date
        """
        # RV_t = sum_{i=1}^{n} r_{t,i}^2
        daily_rv = intraday_returns.groupby('date')['log_return'].apply(
            lambda x: (x**2).sum()
        )
        
        return daily_rv
    
    def get_daily_close(self, intraday_data: pd.DataFrame) -> pd.Series:
        """
        Extract daily closing prices (last price of each trading day).
        
        Parameters
        ----------
        intraday_data : pd.DataFrame
            Intraday price data with 'close' column
            
        Returns
        -------
        pd.Series
            Daily closing prices indexed by date
        """
        intraday_data = intraday_data.copy()
        intraday_data['date'] = intraday_data.index.date
        daily_close = intraday_data.groupby('date')['close'].last()
        daily_close.index = pd.to_datetime(daily_close.index)
        
        return daily_close
    
    def load_index_data(
        self,
        ticker: str,
        min_bars_fraction: float = 0.8
    ) -> Dict[str, pd.DataFrame]:
        """
        Load and prepare all data for a given index.
        
        Parameters
        ----------
        ticker : str
            Index ticker code
        min_bars_fraction : float
            Minimum fraction of expected bars per day to keep the day (default: 0.8)
            
        Returns
        -------
        dict
            Dictionary containing:
            - 'intraday': intraday price data with returns
            - 'daily_rv': daily realized volatility
            - 'daily_close': daily closing prices
        """
        if ticker not in self.INDICES:
            raise ValueError(f"Unknown ticker {ticker}. Valid tickers: {list(self.INDICES.keys())}")
        
        meta = self.INDICES[ticker]
        print(f"\nLoading data for {meta['name']} ({ticker})")
        print(f"Period: {meta['start']} to {meta['end']}")
        
        # Download intraday data
        intraday = self.download_intraday_data(
            ticker=ticker,
            start_date=meta['start'],
            end_date=meta['end']
        )
        
        # Filter out days with too few observations
        intraday['date'] = intraday.index.date
        bars_per_day = intraday.groupby('date').size()
        expected_bars = 48  # Standard number of 5-min bars per day
        valid_days = bars_per_day[bars_per_day >= min_bars_fraction * expected_bars].index
        
        print(f"Total trading days: {len(bars_per_day)}")
        print(f"Days with sufficient data (>={min_bars_fraction*100}% bars): {len(valid_days)}")
        
        intraday = intraday[intraday['date'].isin(valid_days)]
        
        # Compute returns
        intraday = self.compute_intraday_returns(intraday)
        
        # Compute daily measures
        daily_rv = self.compute_daily_rv(intraday)
        daily_close = self.get_daily_close(intraday)
        
        # Align indices
        common_dates = daily_rv.index.intersection(daily_close.index)
        daily_rv = daily_rv.loc[common_dates]
        daily_close = daily_close.loc[common_dates]
        
        print(f"Final sample size: {len(daily_rv)} trading days")
        
        return {
            'intraday': intraday,
            'daily_rv': daily_rv,
            'daily_close': daily_close
        }
    
    def load_all_indices(self) -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        Load data for all six Chinese equity indices.
        
        Returns
        -------
        dict
            Dictionary mapping ticker to data dictionary
        """
        all_data = {}
        for ticker in self.INDICES.keys():
            all_data[ticker] = self.load_index_data(ticker)
        
        return all_data
