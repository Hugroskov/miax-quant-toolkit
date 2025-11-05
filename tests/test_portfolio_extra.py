import numpy as np
import pandas as pd
from quant_toolkit.core.portfolio import Portfolio
from quant_toolkit.core.timeseries import PriceSeries

def _mk_ps(dates, prices, sym):
    ts = pd.to_datetime(dates, utc=True)
    df = pd.DataFrame({
        "ts": ts,
        "open": prices, "high": prices, "low": prices, "close": prices,
        "adj_close": prices, "volume": 1,
        "currency": "USD", "symbol": sym, "source": "test", "freq": "1d",
        "dividend": np.nan, "split_factor": np.nan, "exchange": np.nan
    }).set_index("ts")
    return PriceSeries.from_normalized(df, symbol=sym, source="test", currency="USD", freq="1d")

def test_max_drawdown_simple():
    # Sube a 120, cae a 90 (-25%), luego recupera
    A = _mk_ps(["2025-01-01","2025-01-02","2025-01-03","2025-01-04","2025-01-05"],
               [100,120,90,95,130], "A")
    port = Portfolio(weights={"A":1.0}, series={"A":A})
    mdd = port.max_drawdown()
    assert mdd["mdd"] < 0
    assert abs(mdd["mdd"] - (-0.25)) < 1e-6

def test_correlations_identity():
    # B es un escalado de A => retornos idénticos => corr = 1
    A = _mk_ps(["2025-01-01","2025-01-02","2025-01-03","2025-01-04","2025-01-05"],
               [100,101,102,103,104], "A")
    B = _mk_ps(["2025-01-01","2025-01-02","2025-01-03","2025-01-04","2025-01-05"],
               [200,202,204,206,208], "B")
    port = Portfolio(weights={"A":0.5,"B":0.5}, series={"A":A,"B":B})
    C = port.correlations()
    assert "A" in C.columns and "B" in C.columns
    assert abs(C.loc["A","B"] - 1.0) < 1e-12
