"""
Public QC Strategy Framework - Universe Module

Handles universe selection, coarse/fine filtering, and security screening.
Manages the investment universe for both long and short strategies.
"""

from datetime import datetime
from AlgorithmImports import *


class StrategyUniverseManager:
    """Manages universe selection and security filtering."""

    def __init__(self, algorithm):
        """
        Initialize the universe manager.
        
        Args:
            algorithm: Reference to the QCAlgorithm instance
        """
        self.algorithm = algorithm
        self.coarse_count = 2000
        self.max_universe = 150
        self.min_ipo_days = 365

    def coarse_selection(self, coarse):
        """
        Perform coarse universe selection.
        
        Filters for liquid, tradable equities with:
        - Price > $5
        - Dollar volume > $20M
        - Fundamental data available
        
        Args:
            coarse: Coarse universe data from QCAlgorithm
            
        Returns:
            List of symbols meeting criteria, sorted by dollar volume
        """
        filtered = [
            c for c in coarse
            if c.HasFundamentalData
            and c.Price is not None and c.Price > 5
            and c.DollarVolume is not None and c.DollarVolume > 2e7
        ]
        filtered.sort(key=lambda c: c.DollarVolume, reverse=True)
        return [c.Symbol for c in filtered[:self.coarse_count]]

    def fine_selection(self, fine, current_month, portfolio_manager):
        """
        Perform fine universe selection.
        
        Selects top market cap names for long positions and builds short candidate
        universe with fundamental filters (market cap minimum, IPO age requirement).
        
        Args:
            fine: Fine universe data from QCAlgorithm
            current_month: Current month to track monthly updates
            portfolio_manager: PortfolioManager instance for updating top set
            
        Returns:
            Tuple of (short_candidates, top_set_symbols)
        """
        today = self.algorithm.time.date()

        # Update top set monthly: top 4 by market cap
        portfolio_manager.update_top_set(fine, current_month)
        top_set = portfolio_manager.get_top_set()

        # Filter for short candidates
        kept = []
        for f in fine:
            # Minimum market cap filter
            if not f.MarketCap or f.MarketCap < 1_000_000_000:
                continue

            # IPO date validation
            sr = f.SecurityReference
            if sr is None or sr.IPODate is None:
                continue

            days_since_ipo = (today - sr.IPODate.date()).days
            if days_since_ipo < self.min_ipo_days:
                continue

            kept.append(f)

        # Sort by dollar volume for ordering
        kept.sort(key=lambda f: f.DollarVolume, reverse=True)
        short_candidates = [f.Symbol for f in kept[:self.max_universe]]

        # Update portfolio manager with active universe
        portfolio_manager.set_active_universe(short_candidates)

        # Return combined set for subscriptions
        return list(set(short_candidates) | top_set)

    def set_coarse_count(self, count):
        """
        Set the number of symbols to keep after coarse selection.
        
        Args:
            count: Number of symbols to keep
        """
        self.coarse_count = int(count)

    def set_max_universe(self, count):
        """
        Set the maximum number of short candidates.
        
        Args:
            count: Maximum short candidate count
        """
        self.max_universe = int(count)

    def set_min_ipo_days(self, days):
        """
        Set the minimum days since IPO requirement.
        
        Args:
            days: Minimum days since IPO
        """
        self.min_ipo_days = int(days)

    def get_coarse_count(self):
        """Get current coarse selection count."""
        return self.coarse_count

    def get_max_universe(self):
        """Get current maximum universe size."""
        return self.max_universe

    def get_min_ipo_days(self):
        """Get current minimum IPO days requirement."""
        return self.min_ipo_days

    @staticmethod
    def validate_symbol(symbol, algorithm):
        """
        Validate that a symbol has required data for analysis.
        
        Args:
            symbol: Symbol to validate
            algorithm: Reference to QCAlgorithm
            
        Returns:
            Boolean indicating if symbol is valid
        """
        if not algorithm.securities.contains_key(symbol):
            return False
        
        sec = algorithm.securities[symbol]
        if not sec.has_data:
            return False
        
        price = float(sec.Price)
        if price <= 0:
            return False
        
        return True

    @staticmethod
    def get_sorted_by_volume(symbols, algorithm):
        """
        Sort symbols by dollar volume in descending order.
        
        Args:
            symbols: List of symbols to sort
            algorithm: Reference to QCAlgorithm
            
        Returns:
            Sorted list of symbols
        """
        volumes = []
        for sym in symbols:
            if not algorithm.securities.contains_key(sym):
                continue
            sec = algorithm.securities[sym]
            if sec.has_data:
                volumes.append((sym, float(sec.volume)))
        
        volumes.sort(key=lambda x: x[1], reverse=True)
        return [sym for sym, _ in volumes]

    @staticmethod
    def get_sorted_by_price(symbols, algorithm, descending=True):
        """
        Sort symbols by price.
        
        Args:
            symbols: List of symbols to sort
            algorithm: Reference to QCAlgorithm
            descending: If True, sort high to low; else low to high
            
        Returns:
            Sorted list of symbols
        """
        prices = []
        for sym in symbols:
            if not algorithm.securities.contains_key(sym):
                continue
            sec = algorithm.securities[sym]
            if sec.has_data:
                price = float(sec.Price)
                if price > 0:
                    prices.append((sym, price))
        
        prices.sort(key=lambda x: x[1], reverse=descending)
        return [sym for sym, _ in prices]

    def filter_by_price_range(self, symbols, min_price=0, max_price=None):
        """
        Filter symbols by price range.
        
        Args:
            symbols: List of symbols to filter
            min_price: Minimum price (default 0)
            max_price: Maximum price (default None = unlimited)
            
        Returns:
            Filtered list of symbols
        """
        result = []
        for sym in symbols:
            if not self.algorithm.securities.contains_key(sym):
                continue
            sec = self.algorithm.securities[sym]
            price = float(sec.Price)
            
            if price >= min_price:
                if max_price is None or price <= max_price:
                    result.append(sym)
        
        return result

    def filter_by_volume(self, symbols, min_volume):
        """
        Filter symbols by minimum dollar volume.
        
        Args:
            symbols: List of symbols to filter
            min_volume: Minimum dollar volume
            
        Returns:
            Filtered list of symbols
        """
        result = []
        for sym in symbols:
            if not self.algorithm.securities.contains_key(sym):
                continue
            sec = self.algorithm.securities[sym]
            if float(sec.volume) >= min_volume:
                result.append(sym)
        
        return result
