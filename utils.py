from AlgorithmImports import Resolution


def record_vars(algo):
    """
    Records benchmark and strategy performance for plotting.
    """
    try:
        symbol = algo.benchmark_symbol
        history = algo.History([symbol], 2, Resolution.Daily)

        if history.empty:
            algo.Debug("[RECORD VARS] History is empty.")
            return

        latest_price = history.loc[symbol].iloc[-1]["close"]
        if not hasattr(algo, "spy_prices"):
            algo.spy_prices = []

        algo.spy_prices.append(latest_price)

        if len(algo.spy_prices) > 1:
            perf = algo.spy_prices[-1] / algo.spy_prices[0] * algo.initial_cash
            algo.Plot("Strategy Equity", f"{symbol} Benchmark", perf)

            # Debug info
            # algo.Debug(f"[RECORD VARS] Perf: {perf:.2f}, Prices: {algo.spy_prices[-2:]}")
    except Exception as e:
        algo.Debug(f"[RECORD VARS ERROR] {e}")
