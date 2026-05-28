from AlgorithmImports import *
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from strategy_b_submodel.execution import ExecutionManager
from strategy_b_submodel.portfolio import PortfolioManager
from strategy_b_submodel.universe import StrategyUniverseManager
from strategy_b_submodel.alpha import MarketRegimeSignal, SecurityScorer

#STRATEGY B: Regime-aware multi-factor strategy with dynamic allocation and risk management
class StrategyB:
    def __init__(self, algo: QCAlgorithm, allocation=1.0):
        self.algo = algo
        self.allocation = float(allocation)

    def initialize(self):
        a = self.algo
        # Core assets
        a._spy = a.add_equity("SPY", Resolution.DAILY).Symbol
        a.set_benchmark(a._spy)
        
        # Hedge: NEM as gold proxy for EU trading
        a._gld = a.add_equity("NEM", Resolution.DAILY).Symbol
        
        # Market regime: VIX
        a._vix = a.add_data(CBOE, "VIX", Resolution.DAILY).Symbol

        # Module managers attached to this strategy instance
        self.execution_manager = ExecutionManager(a)
        self.portfolio_mgr = PortfolioManager(a)
        self.universe_mgr = StrategyUniverseManager(a)
        self.regime_signal = MarketRegimeSignal(a)
        self.scorer = SecurityScorer(a)

        # Configure universe manager
        self.universe_mgr.set_coarse_count(int(a.get_parameter("coarse_count") or 2000))
        self.universe_mgr.set_max_universe(int(a.get_parameter("max_universe") or 150))
        self.universe_mgr.set_min_ipo_days(int(a.get_parameter("min_ipo_days") or 365))

        # Configure portfolio manager
        self.portfolio_mgr.set_long_gross(float(a.get_parameter("long_gross") or 0.9))
        self.portfolio_mgr.set_short_gross(float(a.get_parameter("short_gross") or 0.6))
        self.portfolio_mgr.set_ml_tilt(float(a.get_parameter("ml_tilt") or 0.25))
        self.portfolio_mgr.set_top_weight_limits(
            float(a.get_parameter("top_weight_min") or 0.0),
            float(a.get_parameter("top_weight_max") or 0.35)
        )

        # Configure scorer
        self.scorer.set_lookback_bars(int(a.get_parameter("lookback_bars") or 260))
        self.scorer.set_sma_length(int(a.get_parameter("sma_len") or 195))
        self.scorer.set_extension_k(float(a.get_parameter("ext_k") or 2.0))
        self.scorer.set_momentum_k(float(a.get_parameter("mom_k") or 1.75))
        self.scorer.set_score_threshold(float(a.get_parameter("score_threshold") or 0.85))

        # Risk parameters
        self._stop_atr = float(a.get_parameter("stop_atr") or 2.0)
        self._long_trail_1 = float(a.get_parameter("long_trail_1") or 0.095)
        self._long_trail_2 = float(a.get_parameter("long_trail_2") or 0.07)
        self._long_trail_3 = float(a.get_parameter("long_trail_3") or 0.0485)
        self._top_n = int(a.get_parameter("top_n") or 1)

        # Universe settings and registration
        a.universe_settings.resolution = Resolution.DAILY
        a.add_universe(self.CoarseSelection, self.FineSelection)

        # Schedule rebalancing and risk checks (using "SPY" string as in original)
        a.schedule.on(
            a.date_rules.every_day("SPY"),
            a.time_rules.after_market_open("SPY", 30),
            self.CheckSignal_Long
        )

        a.schedule.on(
            a.date_rules.month_start("SPY"),
            a.time_rules.after_market_open("SPY", 60),
            self.TrainModel
        )

        a.schedule.on(
            a.date_rules.every(DayOfWeek.MONDAY),
            a.time_rules.after_market_open(a._spy, 30),
            self.Rebalance_Short
        )

        a.schedule.on(
            a.date_rules.every_day(a._spy),
            a.time_rules.after_market_open(a._spy, 160),
            self.RiskCheck_Short
        )

        a.schedule.on(
            a.date_rules.every_day(a._spy),
            a.time_rules.after_market_open(a._spy, 90),
            self.RiskCheck_Long
        )

        a.set_warmup(252)

    # Universe handlers
    def CoarseSelection(self, coarse):
        return self.universe_mgr.coarse_selection(coarse)

    def FineSelection(self, fine):
        return self.universe_mgr.fine_selection(fine, self.algo.time.month, self.portfolio_mgr)

    def on_securities_changed(self, changes):
        if hasattr(self.universe_mgr, 'on_securities_changed'):
            try:
                self.universe_mgr.on_securities_changed(changes)
            except Exception:
                pass

    # Model training
    def TrainModel(self):
        self.regime_signal.train(self.algo._vix, self.algo._spy)

    # Daily long signal evaluation
    def CheckSignal_Long(self):
        a = self.algo
        if a.is_warming_up:
            return

        # Exit longs not in top set
        self.execution_manager.liquidate_non_top_longs(
            self.portfolio_mgr.get_top_set(),
            a._spy,
            a._gld
        )

        # Get market data
        vix_hist = a.history([a._vix], 100, Resolution.DAILY)
        spy_hist = a.history([a._spy], 200, Resolution.DAILY)
        if vix_hist.empty or spy_hist.empty:
            return

        if "close" not in vix_hist.columns or "close" not in spy_hist.columns:
            return

        # Extract VIX closes
        if isinstance(vix_hist.index, pd.MultiIndex):
            if a._vix not in vix_hist.index.get_level_values(0):
                return
            vix_closes = vix_hist.xs(a._vix)["close"].values
        else:
            if a._vix not in vix_hist.index:
                return
            vix_closes = vix_hist.loc[a._vix]["close"].values

        # Extract SPY closes
        if isinstance(spy_hist.index, pd.MultiIndex):
            if a._spy not in spy_hist.index.get_level_values(0):
                return
            spy_closes = spy_hist.xs(a._spy)["close"].values
        else:
            if a._spy not in spy_hist.index:
                return
            spy_closes = spy_hist.loc[a._spy]["close"].values

        if len(vix_closes) < 50 or len(spy_closes) < 200:
            return

        # Calculate regime signals
        current_vix = float(vix_closes[-1])
        vix_sma = float(np.mean(vix_closes[-20:]))
        vix_p80 = float(np.percentile(vix_closes, 80))

        spy_current = float(spy_closes[-1])
        spy_sma50 = float(np.mean(spy_closes[-50:]))
        spy_sma200 = float(np.mean(spy_closes[-200:]))
        spy_5d_ret = float(spy_closes[-1] / spy_closes[-5] - 1)

        # Get ML signal
        ml_bullish, _ = self.regime_signal.get_signal(vix_closes, spy_closes)

        LG = self.portfolio_mgr.get_long_gross() * self.allocation

        # Regime-based allocation
        if current_vix > vix_p80 and spy_5d_ret < -0.03:
            weight = 1.0 if ml_bullish else 0.85
            eq_w = LG * weight
            self.portfolio_mgr.allocate_top_positions(
                eq_w,
                list(self.portfolio_mgr.get_top_set()),
                ml_bullish=ml_bullish,
                execution_mgr=self.execution_manager
            )
            self.execution_manager.safe_set_holdings(a._gld, LG * (1.0 - weight))
            return

        if current_vix < 13 and spy_current > spy_sma50 * 1.05:
            self.portfolio_mgr.allocate_top_positions(
                LG * 0.40,
                list(self.portfolio_mgr.get_top_set()),
                ml_bullish=ml_bullish,
                execution_mgr=self.execution_manager
            )
            self.execution_manager.safe_set_holdings(a._gld, LG * 0.40)
            return

        if 20 < current_vix < vix_sma:
            weight = 0.85 if ml_bullish else 0.70
            eq_w = LG * weight
            self.portfolio_mgr.allocate_top_positions(
                eq_w,
                list(self.portfolio_mgr.get_top_set()),
                ml_bullish=ml_bullish,
                execution_mgr=self.execution_manager
            )
            self.execution_manager.safe_set_holdings(a._gld, LG * (1.0 - weight))
            return

        if current_vix > vix_sma * 1.2:
            self.portfolio_mgr.allocate_top_positions(
                0.0,
                list(self.portfolio_mgr.get_top_set()),
                ml_bullish=ml_bullish,
                execution_mgr=self.execution_manager
            )
            self.execution_manager.safe_set_holdings(a._gld, LG * 0.50)
            return

        if spy_current > spy_sma200:
            base = 0.90 if ml_bullish else 0.70
            self.portfolio_mgr.allocate_top_positions(
                LG * base,
                list(self.portfolio_mgr.get_top_set()),
                ml_bullish=ml_bullish,
                execution_mgr=self.execution_manager
            )
            self.execution_manager.safe_set_holdings(a._gld, LG * (1.0 - base))
        else:
            self.portfolio_mgr.allocate_top_positions(
                LG * 0.30,
                list(self.portfolio_mgr.get_top_set()),
                ml_bullish=ml_bullish,
                execution_mgr=self.execution_manager
            )
            self.execution_manager.safe_set_holdings(a._gld, LG * 0.50)

    # Daily long risk management
    def RiskCheck_Long(self):
        self.execution_manager.check_long_trailing_stops(
            self._long_trail_1,
            self._long_trail_2,
            self._long_trail_3
        )

    # Weekly short rebalancing
    def Rebalance_Short(self):
        a = self.algo
        if a.is_warming_up:
            return

        active = self.portfolio_mgr.get_active_universe()
        if not active:
            return

        scored = []
        for sym in active:
            if sym == a._spy:
                continue
            if not self.universe_mgr.validate_symbol(sym, a):
                continue

            meets_criteria, score_info = self.scorer.meets_criteria(sym)
            if not meets_criteria or score_info is None:
                continue

            score, close_now, atr20 = score_info
            scored.append((score, sym, close_now, atr20))

        scored.sort(reverse=True, key=lambda x: x[0])
        picked = scored[:self._top_n]
        selected = [sym for _, sym, _, _ in picked]

        # Exit unselected shorts
        self.execution_manager.liquidate_non_selected_shorts(selected, a._spy, a._gld)

        # Enter selected shorts
        if selected:
            w = -abs(self.portfolio_mgr.get_short_gross() * self.allocation) / float(len(selected))
            for _, sym, close_now, atr20 in picked:
                self.execution_manager.safe_set_holdings(sym, w)
                self.execution_manager.record_short_entry(sym, close_now, atr20)

    # Daily short risk check
    def RiskCheck_Short(self):
        self.execution_manager.check_short_atr_stops(self._stop_atr)


class CBOE(PythonData):
    def GetSource(self, config, date, isLive):
        return SubscriptionDataSource(
            "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
            SubscriptionTransportMedium.REMOTE_FILE
        )

    def Reader(self, config, line, date, isLive):
        if not (line.strip() and line[0].isdigit()):
            return None

        data = line.split(',')
        if len(data) < 5:
            return None

        date_parts = data[0].split('/')
        if len(date_parts) != 3:
            return None

        month_str, day_str, year_str = date_parts
        if not (month_str.isdigit() and day_str.isdigit() and year_str.isdigit()):
            return None

        month = int(month_str)
        day = int(day_str)
        year = int(year_str)
        if month < 1 or month > 12 or year < 1900 or year > 2100:
            return None

        is_leap = (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))
        mdays = [31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        if day < 1 or day > mdays[month - 1]:
            return None

        def is_float_text(value):
            if not value:
                return False
            if value[0] in '+-':
                value = value[1:]
            if value.count('.') > 1:
                return False
            return value.replace('.', '', 1).isdigit()

        if not all(is_float_text(x) for x in data[1:5]):
            return None

        bar = type(self)()
        bar.Symbol = config.Symbol
        bar.Time = datetime(year, month, day)
        bar.Value = float(data[4])
        bar["close"] = float(data[4])
        bar["open"] = float(data[1])
        bar["high"] = float(data[2])
        bar["low"] = float(data[3])
        return bar
