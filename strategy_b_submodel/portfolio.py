"""
Public QC Strategy Framework - Portfolio Module

Manages portfolio state, position tracking, and allocation logic.
Handles top set management and weight distribution.
"""

import numpy as np
from AlgorithmImports import *


class PortfolioManager:
    """Manages portfolio state, positions, and allocation decisions."""

    def __init__(self, algorithm):
        """
        Initialize the portfolio manager.
        
        Args:
            algorithm: Reference to the QCAlgorithm instance
        """
        self.algorithm = algorithm
        self.top_set = set()
        self.active = []
        self.last_top_month = -1
        
        # Configuration parameters
        self.long_gross = 0.9
        self.short_gross = 0.6
        self.ml_tilt = 0.25
        self.top_weight_max = 0.35
        self.top_weight_min = 0.0

    def update_top_set(self, fine, current_month):
        """
        Update the top set of stocks for long positions.
        
        Selects the top 4 stocks by market cap monthly.
        
        Args:
            fine: List of fundamental data
            current_month: Current month (to determine if update needed)
        """
        if current_month != self.last_top_month:
            fine_mc = [f for f in fine if f.MarketCap and f.MarketCap > 0]
            fine_mc.sort(key=lambda f: f.MarketCap, reverse=True)
            self.top_set = set([f.Symbol for f in fine_mc[:4]])
            self.last_top_month = current_month

    def get_top_set(self):
        """Get the current top set of stocks."""
        return self.top_set

    def set_active_universe(self, symbols):
        """
        Set the active universe of short candidates.
        
        Args:
            symbols: List of candidate symbols for shorting
        """
        self.active = symbols

    def get_active_universe(self):
        """Get the active universe of short candidates."""
        return self.active

    def pick_overweight_symbol(self, symbols):
        """
        Select the highest market cap symbol for overweighting.
        
        Args:
            symbols: List of symbols to choose from (typically top set)
            
        Returns:
            Symbol with highest market cap, or first symbol if no cap data
        """
        best = symbols[0]
        best_cap = -1.0

        for sym in symbols:
            cap_val = -1.0
            sec = self.algorithm.securities[sym] if self.algorithm.securities.contains_key(sym) else None
            if sec is not None and sec.Fundamentals is not None:
                cap = sec.Fundamentals.MarketCap
                if cap and cap > 0:
                    cap_val = float(cap)

            if cap_val > best_cap:
                best_cap = cap_val
                best = sym

        return best

    def allocate_top_positions(self, total_weight, symbols, ml_bullish=False, execution_mgr=None):
        """
        Allocate capital to top long positions with optional ML tilt.
        
        When ML is bullish, overweight the highest market cap stock.
        
        Args:
            total_weight: Total gross weight to allocate
            symbols: List of top symbols to allocate to
            ml_bullish: Whether ML signal is bullish (for tilt)
            execution_mgr: ExecutionManager instance for placing orders
        """
        if not symbols or not execution_mgr:
            return

        TW = float(total_weight)
        if TW <= 0:
            for sym in symbols:
                if self.algorithm.portfolio[sym].invested and self.algorithm.portfolio[sym].quantity > 0:
                    self.algorithm.liquidate(sym)
            return

        n = len(symbols)
        base = TW / float(n)
        weights = np.array([base] * n, dtype=float)

        # Apply ML tilt: increase overweight on highest market cap stock
        if ml_bullish and self.ml_tilt > 0 and n >= 2:
            ow = self.pick_overweight_symbol(symbols)
            i_ow = symbols.index(ow)
            extra = base * float(self.ml_tilt)
            weights[i_ow] += extra
            sub = extra / float(n - 1)
            for i in range(n):
                if i != i_ow:
                    weights[i] -= sub

        # Cap and renormalize weights
        weights = execution_mgr.cap_and_renormalize(
            weights,
            TW,
            self.top_weight_min,
            self.top_weight_max
        )

        # Place orders and track trailing stops
        for i, sym in enumerate(symbols):
            w = float(weights[i])
            execution_mgr.safe_set_holdings(sym, w)
            execution_mgr.ensure_long_trail_state(sym, w)

    def get_long_gross(self):
        """Get configured long gross weight."""
        return self.long_gross

    def get_short_gross(self):
        """Get configured short gross weight."""
        return self.short_gross

    def get_ml_tilt(self):
        """Get configured ML tilt factor."""
        return self.ml_tilt

    def set_long_gross(self, value):
        """Set long gross weight."""
        self.long_gross = float(value)

    def set_short_gross(self, value):
        """Set short gross weight."""
        self.short_gross = float(value)

    def set_ml_tilt(self, value):
        """Set ML tilt factor."""
        self.ml_tilt = float(value)

    def set_top_weight_limits(self, wmin, wmax):
        """
        Set weight constraints for top positions.
        
        Args:
            wmin: Minimum individual position weight
            wmax: Maximum individual position weight
        """
        self.top_weight_min = float(wmin)
        self.top_weight_max = float(wmax)

    def get_current_positions(self, symbol_type=SecurityType.EQUITY):
        """
        Get all current positions of a given type.
        
        Args:
            symbol_type: Security type to filter (default: EQUITY)
            
        Returns:
            Dict of {symbol: quantity}
        """
        positions = {}
        for kvp in self.algorithm.portfolio:
            sym = kvp.key
            if sym.security_type != symbol_type:
                continue
            holding = kvp.value
            if holding.invested:
                positions[sym] = holding.quantity
        return positions

    def get_position_weight(self, symbol):
        """
        Get current portfolio weight of a position.
        
        Args:
            symbol: The symbol to check
            
        Returns:
            Portfolio weight as percentage of total portfolio value
        """
        pv = float(self.algorithm.portfolio.total_portfolio_value)
        if pv <= 0:
            return 0.0
        holding = self.algorithm.portfolio[symbol]
        return float(holding.HoldingsValue) / pv

    def get_leverage(self):
        """
        Get current portfolio leverage.
        
        Returns:
            Gross leverage (sum of absolute position weights)
        """
        gross = 0.0
        pv = float(self.algorithm.portfolio.total_portfolio_value)
        if pv <= 0:
            return 0.0
        
        for kvp in self.algorithm.portfolio:
            holding = kvp.value
            if holding.invested:
                gross += abs(float(holding.HoldingsValue) / pv)
        
        return gross

    def get_short_count(self):
        """Get count of active short positions."""
        count = 0
        for kvp in self.algorithm.portfolio:
            holding = kvp.value
            if holding.invested and holding.quantity < 0:
                count += 1
        return count

    def get_long_count(self):
        """Get count of active long positions."""
        count = 0
        for kvp in self.algorithm.portfolio:
            holding = kvp.value
            if holding.invested and holding.quantity > 0:
                count += 1
        return count
