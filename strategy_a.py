from AlgorithmImports import *


class StrategyA:
    """Simple buy-and-hold Strategy A implementation."""

    def __init__(self, algo: QCAlgorithm, allocation=1.0):
        self.algo = algo
        self.allocation = float(allocation)

    def initialize(self):
        a = self.algo

        # Simple buy-and-hold strategy for AAPL.
        a._aapl = a.add_equity("AAPL", Resolution.DAILY).Symbol
        a.set_benchmark(a._aapl)
        # Defer allocation until after warmup / price data is available
        self._pending_allocation = True

    def on_securities_changed(self, changes):
        # When securities are added, try placing pending initial orders.
        # SecurityChanges attribute names vary between implementations (Added/added/etc.).
        added = None
        for attr in ('Added', 'added', 'AddedSecurities', 'added_securities', 'added_symbols', 'AddedSymbols'):
            added = getattr(changes, attr, None)
            if added:
                break

        if added and self._pending_allocation:
            try:
                self.place_initial_orders()
            except Exception:
                pass

    def place_initial_orders(self):
        a = self.algo
        if not getattr(a, '_aapl', None):
            return
        if a.is_warming_up:
            return

        sym = a._aapl
        if not a.securities.contains_key(sym):
            return
        sec = a.securities[sym]
        if not getattr(sec, 'has_data', False):
            return

        # Avoid duplicate orders
        try:
            if a.portfolio[sym].invested:
                self._pending_allocation = False
                return
        except Exception:
            pass

        a.set_holdings(sym, self.allocation)
        self._pending_allocation = False
