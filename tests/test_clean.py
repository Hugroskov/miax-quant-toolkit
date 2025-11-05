import numpy as np
import pandas as pd
from quant_toolkit.core.timeseries import PriceSeries
from quant_toolkit.io.clean import CleanPolicy, winsorize_df
from quant_toolkit.io.schema import normalize_df

def _mk_ps(dates: list[str], prices: list[float], symbol: str):
    df_raw = pd.DataFrame({"ts": dates, "open": prices, "high": prices, "low": prices, "close": prices, "volume": 1000})
    df = normalize_df(df_raw, symbol=symbol, source="test", currency="USD", freq="1d")
    return PriceSeries.from_normalized(df, symbol=symbol, source="test", currency="USD", freq="1d")

def test_alignment_ffill_limit():
    # A tiene días 01..05; B falta el día 02 y 04 (huecos de tamaño 1 cada uno)
    A = _mk_ps(["2025-01-01","2025-01-02","2025-01-03","2025-01-04","2025-01-05"], [100,101,102,103,104], "A")
    B = _mk_ps(["2025-01-01","2025-01-03","2025-01-05"], [50, 50.5, 51], "B")

    from quant_toolkit.core.portfolio import Portfolio
    port = Portfolio(weights={"A":0.5,"B":0.5}, series={"A":A,"B":B})

    # Sin política = inner: intersección son días (01,03,05) => returns len = 2
    r_inner = port.returns()
    assert len(r_inner) == 2

    # Con ffill(limit=1) y base A: reindex a (01..05), rellena 02 y 04
    policy = CleanPolicy(alignment="ffill", base="A", ffill_max_gap=1)
    r_ffill = port.returns(policy=policy)
    # Índice de returns debe tener 4 valores (5 días -> 4 retornos)
    assert len(r_ffill) == 4

def test_winsorize_df_basic():
    df = pd.DataFrame({"x":[1,2,3,1000], "y":[10,10,10,10]})
    df_w = winsorize_df(df, cols=["x"], lo=0.05, hi=0.95)
    # 'x' debe haber sido recortada hacia valores cercanos a cuantiles 5/95
    assert df_w["x"].max() <= 1000
    assert df_w["x"].iloc[-1] < 1000
