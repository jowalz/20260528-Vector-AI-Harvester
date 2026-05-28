"""
Public QC Strategy Framework - Alpha Module

Handles machine learning models, feature generation, and trading signals.
Generates both market regime signals and individual security scores.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from AlgorithmImports import *


class MarketRegimeSignal:
    """Generates market regime signals for allocation decisions."""

    def __init__(self, algorithm):
        """
        Initialize market regime signal generator.
        
        Args:
            algorithm: Reference to the QCAlgorithm instance
        """
        self.algorithm = algorithm
        self.model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        self.scaler = StandardScaler()
        self.trained = False
        self.min_training_samples = 504

    def get_features(self, vix_closes, spy_closes):
        """
        Generate ML features from VIX and SPY history.
        
        Creates 11 features covering:
        - VIX levels, trend, and percentile
        - SPY momentum and moving averages
        - Volatility metrics
        
        Args:
            vix_closes: Array of VIX close prices
            spy_closes: Array of SPY close prices
            
        Returns:
            Feature array, or None if insufficient data
        """
        if len(vix_closes) < 50 or len(spy_closes) < 200:
            return None

        # VIX features
        current_vix = vix_closes[-1]
        vix_sma20 = np.mean(vix_closes[-20:])
        vix_sma50 = np.mean(vix_closes[-50:])
        vix_std = np.std(vix_closes[-20:])
        vix_zscore = (current_vix - vix_sma20) / vix_std if vix_std > 0 else 0.0
        vix_percentile = float(np.sum(vix_closes < current_vix)) / float(len(vix_closes))

        # SPY features
        spy_current = spy_closes[-1]
        spy_sma50 = np.mean(spy_closes[-50:])
        spy_sma200 = np.mean(spy_closes[-200:])
        spy_5d_ret = spy_closes[-1] / spy_closes[-5] - 1
        spy_10d_ret = spy_closes[-1] / spy_closes[-10] - 1
        spy_20d_ret = spy_closes[-1] / spy_closes[-20] - 1
        spy_vol = np.std(np.diff(spy_closes[-21:]) / spy_closes[-21:-1])

        return [
            float(current_vix),
            float(vix_zscore),
            float(vix_percentile),
            float(current_vix / vix_sma20) if vix_sma20 != 0 else 1.0,
            float(current_vix / vix_sma50) if vix_sma50 != 0 else 1.0,
            float(spy_5d_ret),
            float(spy_10d_ret),
            float(spy_20d_ret),
            float(spy_current / spy_sma50) if spy_sma50 != 0 else 1.0,
            float(spy_current / spy_sma200) if spy_sma200 != 0 else 1.0,
            float(spy_vol * np.sqrt(252)),
        ]

    def train(self, vix_symbol, spy_symbol):
        """
        Train the monthly ML model.
        
        Creates training labels based on forward 21-day SPY returns (>2% = bullish).
        Uses 800 days of history with 200-bar minimum lookback.
        
        Args:
            vix_symbol: VIX symbol for history
            spy_symbol: SPY symbol for history
            
        Returns:
            Boolean indicating success
        """
        if self.algorithm.is_warming_up:
            return False

        # Get history
        vix_hist = self.algorithm.history([vix_symbol], 800, Resolution.DAILY)
        spy_hist = self.algorithm.history([spy_symbol], 800, Resolution.DAILY)
        
        if vix_hist.empty or spy_hist.empty:
            return False

        if "close" not in vix_hist.columns or "close" not in spy_hist.columns:
            return False

        # Extract time series
        if isinstance(vix_hist.index, pd.MultiIndex):
            if vix_symbol not in vix_hist.index.get_level_values(0):
                return False
            vix_closes = vix_hist.xs(vix_symbol)["close"].values
        else:
            if vix_symbol not in vix_hist.index:
                return False
            vix_closes = vix_hist.loc[vix_symbol]["close"].values

        if isinstance(spy_hist.index, pd.MultiIndex):
            if spy_symbol not in spy_hist.index.get_level_values(0):
                return False
            spy_closes = spy_hist.xs(spy_symbol)["close"].values
        else:
            if spy_symbol not in spy_hist.index:
                return False
            spy_closes = spy_hist.loc[spy_symbol]["close"].values

        if len(vix_closes) < self.min_training_samples or len(spy_closes) < self.min_training_samples:
            return False

        # Create training data
        X, y = [], []
        for i in range(200, len(spy_closes) - 21):
            feats = self.get_features(vix_closes[:i], spy_closes[:i])
            if feats is None:
                continue
            label = 1 if spy_closes[i + 21] / spy_closes[i] > 0.02 else 0
            X.append(feats)
            y.append(label)

        if len(X) < 100:
            return False

        # Train model
        X = np.array(X)
        y = np.array(y)
        self.scaler.fit(X)
        Xs = self.scaler.transform(X)
        self.model.fit(Xs, y)
        self.trained = True
        return True

    def get_signal(self, vix_closes, spy_closes):
        """
        Generate market regime signal.
        
        Args:
            vix_closes: Array of VIX close prices
            spy_closes: Array of SPY close prices
            
        Returns:
            Tuple of (is_bullish, confidence)
            - is_bullish: Boolean, True if model predicts positive return
            - confidence: Float 0-1, model's confidence in prediction
        """
        if not self.trained:
            return False, 0.5

        feats = self.get_features(vix_closes, spy_closes)
        if feats is None:
            return False, 0.5

        X = self.scaler.transform([feats])
        prob_array = self.model.predict_proba(X)[0]
        
        if len(prob_array) == 2:
            prob = float(prob_array[1])
        else:
            prob = 0.7 if self.model.predict(X)[0] == 1 else 0.5

        return prob > 0.6, prob

    def is_trained(self):
        """Check if model has been trained."""
        return self.trained

    def set_min_training_samples(self, count):
        """Set minimum samples required for training."""
        self.min_training_samples = int(count)


class SecurityScorer:
    """Generates trading signals for individual securities."""

    def __init__(self, algorithm):
        """
        Initialize security scorer.
        
        Args:
            algorithm: Reference to the QCAlgorithm instance
        """
        self.algorithm = algorithm
        self.lookback_bars = 260
        self.n_list = [10, 10, 40, 60, 90, 100]
        self.sma_len = 195
        self.ext_k = 2.0
        self.mom_k = 1.75
        self.score_threshold = 0.85

    def _atr(self, df, n):
        """
        Calculate Average True Range.
        
        Args:
            df: DataFrame with OHLC data
            n: Period for ATR calculation
            
        Returns:
            ATR value, or None if insufficient data
        """
        w = df.shape[0]
        if w < n + 1:
            return None
        s = 0.0
        for i in range(1, n + 1):
            hi = float(df["high"].iloc[w - i])
            lo = float(df["low"].iloc[w - i])
            cl = float(df["close"].iloc[w - i])
            s += max(hi - lo, abs(hi - cl), abs(lo - cl))
        return s / float(n)

    def _hurst_like(self, df, n, bump):
        """
        Compute a Hurst-like exponent for trend/mean-reversion characteristics.
        
        Args:
            df: DataFrame with OHLC data
            n: Period for calculation
            bump: Adjustment factor based on period
            
        Returns:
            Hurst exponent, or None if calculation fails
        """
        atr = self._atr(df, n)
        if atr is None or atr <= 0:
            return None

        high_max = float(df["high"].tail(n).max())
        low_min = float(df["low"].tail(n).min())
        span = high_max - low_min
        if span <= 0:
            return None

        h = (np.log(span) - np.log(atr)) / np.log(float(n))
        if h > 0.45:
            h += bump
        elif h < 0.45:
            h -= bump
        return float(h)

    def compute_score(self, symbol):
        """
        Compute comprehensive trading score for a security.
        
        Evaluates trend strength, extension, and momentum filters.
        
        Args:
            symbol: Symbol to score
            
        Returns:
            Tuple of (score, is_extended, has_momentum, close, atr), or None if fails
        """
        df = self.algorithm.history(symbol, self.lookback_bars, Resolution.DAILY)
        if df is None or df.empty:
            return None

        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol)

        if len(df) < max(self.n_list) + 6:
            return None

        # Compute Hurst exponents for multiple periods
        hvals = []
        for n in self.n_list:
            hv = self._hurst_like(df, n, 0.01 + 0.0002 * n)
            if hv is not None:
                hvals.append(hv)

        if len(hvals) < 4:
            return None

        havg = float(sum(hvals) / float(len(hvals)))
        agree = int(sum(1 for x in hvals if x > 0.6))

        close_now = float(df["close"].iloc[-1])
        sma = float(df["close"].tail(self.sma_len).mean())

        atr20 = self._atr(df, 20)
        if atr20 is None or atr20 <= 0:
            return None

        close_5 = float(df["close"].iloc[-5])

        ext_ok = (close_now - sma) > self.ext_k * atr20
        mom_ok = (close_now - close_5) > self.mom_k * atr20
        score = havg + 0.02 * max(0, agree - 3)

        return float(score), bool(ext_ok), bool(mom_ok), close_now, float(atr20)

    def meets_criteria(self, symbol):
        """
        Check if security meets all trading criteria.
        
        Args:
            symbol: Symbol to evaluate
            
        Returns:
            Tuple of (meets_criteria, score_info), or (False, None) if fails
        """
        result = self.compute_score(symbol)
        if result is None:
            return False, None

        score, ext_ok, mom_ok, close_now, atr20 = result
        if score >= self.score_threshold and ext_ok and mom_ok:
            return True, (score, close_now, atr20)

        return False, None

    def set_lookback_bars(self, bars):
        """Set lookback period for score calculation."""
        self.lookback_bars = int(bars)

    def set_sma_length(self, length):
        """Set SMA length for extension calculation."""
        self.sma_len = int(length)

    def set_extension_k(self, k):
        """Set extension threshold multiplier."""
        self.ext_k = float(k)

    def set_momentum_k(self, k):
        """Set momentum threshold multiplier."""
        self.mom_k = float(k)

    def set_score_threshold(self, threshold):
        """Set minimum score threshold for trading."""
        self.score_threshold = float(threshold)
