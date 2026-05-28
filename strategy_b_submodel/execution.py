"""
Public QC Strategy Framework - Execution Module

Handles order placement, position sizing, and risk management.
Provides safe order execution respecting portfolio constraints.
"""

import numpy as np
from AlgorithmImports import *


class ExecutionManager:
    """Manages order execution and risk management for the strategy."""

    def __init__(self, algorithm):
        """
        Initialize the execution manager.
        
        Args:
            algorithm: Reference to the QCAlgorithm instance
        """
        self.algorithm = algorithm
        self.long_trail = {}
        self.entry = {}
        
    def safe_set_holdings(self, symbol, target_weight):
        """
        Place an order with portfolio margin constraints.
        
        Respects available margin and clips target weight to prevent margin calls.
        
        Args:
            symbol: The symbol to trade
            target_weight: Desired portfolio weight (-1 to 1)
        """
        pv = float(self.algorithm.portfolio.total_portfolio_value)
        if pv <= 0:
            return
            
        mr = float(self.algorithm.portfolio.margin_remaining)
        max_abs = max(0.0, mr / pv)
        w = float(np.clip(float(target_weight), -max_abs, max_abs))
        self.algorithm.set_holdings(symbol, w)

    def cap_and_renormalize(self, weights, total, wmin, wmax):
        """
        Cap individual weights and renormalize to target allocation.
        
        Ensures each weight is within [wmin, wmax] and sum equals target total
        through iterative adjustment.
        
        Args:
            weights: Array of portfolio weights
            total: Target total weight (usually <= 1.0)
            wmin: Minimum weight per position (0 if no constraint)
            wmax: Maximum weight per position (0 if no constraint)
            
        Returns:
            np.array: Adjusted weights
        """
        w = np.array(weights, dtype=float)
        n = len(w)
        if n == 0:
            return w

        if wmin > 0:
            w = np.maximum(w, wmin)
        if wmax > 0:
            w = np.minimum(w, wmax)

        target = float(total)
        for _ in range(10):
            s = float(np.sum(w))
            diff = target - s
            if abs(diff) < 1e-8:
                break

            if diff > 0:
                adjustable = [i for i in range(n) if (wmax <= 0 or w[i] < wmax - 1e-12)]
            else:
                adjustable = [i for i in range(n) if (wmin <= 0 or w[i] > wmin + 1e-12)]

            if not adjustable:
                break

            incr = diff / float(len(adjustable))
            for i in adjustable:
                w[i] += incr

            if wmin > 0:
                w = np.maximum(w, wmin)
            if wmax > 0:
                w = np.minimum(w, wmax)

        return w

    def liquidate_position(self, symbol):
        """
        Liquidate a position completely.
        
        Args:
            symbol: The symbol to liquidate
        """
        self.algorithm.liquidate(symbol)
        self.long_trail.pop(symbol, None)
        self.entry.pop(symbol, None)

    def liquidate_non_top_longs(self, top_set, spy, gld):
        """
        Exit long positions that are not in the top set.
        
        Args:
            top_set: Set of symbols to keep as longs
            spy: SPY symbol (to exclude)
            gld: GLD/hedge symbol (to exclude)
        """
        for kvp in self.algorithm.portfolio:
            sym = kvp.key
            if sym.security_type != SecurityType.EQUITY:
                continue
            if sym in (spy, gld):
                continue
            holding = kvp.value
            if holding.invested and holding.quantity > 0 and sym not in top_set:
                self.liquidate_position(sym)

    def liquidate_non_selected_shorts(self, selected, spy, gld):
        """
        Exit short positions that are not in the selected list.
        
        Args:
            selected: List of symbols to keep as shorts
            spy: SPY symbol (to exclude)
            gld: GLD/hedge symbol (to exclude)
        """
        for kvp in self.algorithm.portfolio:
            sym = kvp.key
            if sym in (spy, gld):
                continue
            holding = kvp.value
            if holding.invested and holding.quantity < 0 and sym not in selected:
                self.liquidate_position(sym)

    def ensure_long_trail_state(self, symbol, target_weight):
        """
        Initialize or update trailing stop state for a long position.
        
        Args:
            symbol: The symbol being tracked
            target_weight: The target weight for this position
        """
        if not self.algorithm.securities.contains_key(symbol):
            return
            
        px = float(self.algorithm.securities[symbol].Price)
        if px <= 0:
            return
            
        st = self.long_trail.get(symbol)
        if st is None:
            self.long_trail[symbol] = {
                "high": px,
                "stage": 0,
                "target_w": float(target_weight)
            }
        else:
            st["target_w"] = float(target_weight)

    def check_long_trailing_stops(self, long_trail_1, long_trail_2, long_trail_3):
        """
        Apply trailing stop exits to long positions.
        
        Uses a 3-stage trailing stop mechanism:
        - Stage 0->1: First trailing stop hit, reduce to 2/3
        - Stage 1->2: Second trailing stop hit, reduce to 1/3
        - Stage 2->3: Third trailing stop hit, liquidate
        
        Args:
            long_trail_1: First trailing stop threshold (drawdown %)
            long_trail_2: Second trailing stop threshold (drawdown %)
            long_trail_3: Third trailing stop threshold (drawdown %)
        """
        if self.algorithm.is_warming_up:
            return

        for sym in list(self.long_trail.keys()):
            if (
                not self.algorithm.securities.contains_key(sym)
                or not self.algorithm.portfolio[sym].invested
                or self.algorithm.portfolio[sym].quantity <= 0
            ):
                self.long_trail.pop(sym, None)
                continue

            px = float(self.algorithm.securities[sym].price)
            if px <= 0:
                continue

            st = self.long_trail.get(sym)
            if st is None:
                continue

            if px > float(st["high"]):
                st["high"] = px

            high = float(st["high"])
            if high <= 0:
                continue

            dd = (high - px) / high
            stage = int(st["stage"])
            full_target_w = float(st["target_w"])

            if stage == 0 and dd >= long_trail_1:
                new_w = full_target_w * (2.0 / 3.0)
                self.safe_set_holdings(sym, new_w)
                st["stage"] = 1
                st["high"] = px
            elif stage == 1 and dd >= long_trail_2:
                new_w = full_target_w * (1.0 / 3.0)
                self.safe_set_holdings(sym, new_w)
                st["stage"] = 2
                st["high"] = px
            elif stage == 2 and dd >= long_trail_3:
                self.liquidate_position(sym)

    def check_short_atr_stops(self, stop_atr_multiplier):
        """
        Exit short positions when losses exceed ATR-based stop levels.
        
        Args:
            stop_atr_multiplier: Multiple of entry ATR for stop placement
        """
        if self.algorithm.is_warming_up:
            return

        exits = []
        for sym, info in list(self.entry.items()):
            if not self.algorithm.securities.contains_key(sym) or not self.algorithm.portfolio[sym].invested:
                self.entry.pop(sym, None)
                continue

            if self.algorithm.portfolio[sym].quantity >= 0:
                self.entry.pop(sym, None)
                continue

            price = float(self.algorithm.securities[sym].Price)
            if price <= 0:
                continue

            entry = float(info["entry_price"])
            atr = float(info["entry_atr"])
            if atr <= 0:
                continue

            if (price - entry) > stop_atr_multiplier * atr:
                exits.append(sym)

        for sym in exits:
            self.liquidate_position(sym)

    def record_short_entry(self, symbol, entry_price, entry_atr):
        """
        Record entry information for short position risk tracking.
        
        Args:
            symbol: The short symbol
            entry_price: Entry price for stop calculation
            entry_atr: Entry ATR for stop calculation
        """
        if symbol not in self.entry:
            self.entry[symbol] = {
                "entry_price": entry_price,
                "entry_atr": entry_atr
            }

    def get_entry_price(self, symbol):
        """Get recorded entry price for a symbol."""
        if symbol in self.entry:
            return float(self.entry[symbol]["entry_price"])
        return None

    def get_entry_atr(self, symbol):
        """Get recorded entry ATR for a symbol."""
        if symbol in self.entry:
            return float(self.entry[symbol]["entry_atr"])
        return None
