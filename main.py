from AlgorithmImports import *
from datetime import timedelta
from strategy_a import StrategyA
from strategy_b import StrategyB
from utils import record_vars

# Developed by Jo Walz | https://github.com/jowalz
# Quantitative Research & AI Systems Lab
# Experimental ML-driven systematic trading research
# Adaptive alpha models | Portfolio optimization | Regime-aware systems

#example of a multi-algo strategy combining Strategy A and Strategy B with dynamic allocation
class VectorHarvestAI(QCAlgorithm):
    def Initialize(self):
        # Set start date
        # self.set_start_date(2026, 1, 1)
        self.set_start_date(self.end_date - timedelta(5*365))
        self.initial_cash = 100000
        self.set_cash(self.initial_cash)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.minimum_order_margin_portfolio_percentage = 0

        # Warm up historical data before placing initial trades
        self.set_warmup(timedelta(days=5))

        # Add benchmark
        self.benchmark_symbol = "SPY"
        self.spy_prices = []
        equity = self.add_equity(self.benchmark_symbol, Resolution.DAILY)
        self.set_benchmark(equity.symbol)

        # Target strategy allocations
        self.strategy_a_allocation = 0.0
        self.strategy_b_allocation = 1.0
        
        # Multi-algo strategy setup
        self.StrategyA = StrategyA(self, allocation=self.strategy_a_allocation)
        self.StrategyA.initialize()

        self.StrategyB = StrategyB(self, allocation=self.strategy_b_allocation)
        self.StrategyB.initialize()

        self.set_benchmark(self.benchmark_symbol)

    def OnData(self, data):
        if self.is_warming_up:
            return

        # Ensure strategies place initial orders only after warmup
        try:
            if hasattr(self.StrategyA, 'place_initial_orders'):
                self.StrategyA.place_initial_orders()
        except Exception:
            pass

        try:
            if hasattr(self.StrategyB, 'place_initial_orders'):
                self.StrategyB.place_initial_orders()
        except Exception:
            pass

        record_vars(self)

    # Universe changes
    def OnSecuritiesChanged(self, changes):
        self.StrategyA.on_securities_changed(changes)
        self.StrategyB.on_securities_changed(changes)