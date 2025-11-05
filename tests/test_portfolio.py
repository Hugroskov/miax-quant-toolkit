import numpy as np
from pathlib import Path

from quant_toolkit.extractors.dummy_csv import CSVPriceSource
from quant_toolkit.core.portfolio import Portfolio


def _src_with_samples():
    root = Path(__file__).resolve().parents[1]  # raíz del repo
    a = root / "data" / "samples" / "ohlc_sample.csv"
    b = root / "data" / "samples" / "ohlc_sample_mixed.csv"
    assert a.exists() and b.exists()
    return CSVPriceSource({"A": str(a), "B": str(b)})


def test_portfolio_returns_and_stats():
    src = _src_with_samples()
    psA = src.get_history("A")
    psB = src.get_history("B")

    port = Portfolio(weights={"A": 0.6, "B": 0.4}, series={"A": psA, "B": psB})

    r = port.returns()
    # longitud esperada = intersección temporal - 1
    expected_min = min(len(psA.data), len(psB.data)) - 1
    assert len(r) == expected_min
    assert (r.index.is_monotonic_increasing)

    s = port.stats()
    for k in ["mu_daily", "sigma_daily", "mu_annual", "sigma_annual", "sharpe_daily"]:
        assert k in s
        assert np.isfinite(s[k]) or np.isnan(s[k]) is False  # debe ser finito

def test_montecarlo_shapes_and_positive():
    src = _src_with_samples()
    psA = src.get_history("A")
    psB = src.get_history("B")
    port = Portfolio(weights={"A": 0.6, "B": 0.4}, series={"A": psA, "B": psB})

    mc = port.monte_carlo(horizon_days=30, n_paths=200, model="GBM", seed=123)
    assert mc.shape == (30, 200)
    assert np.isfinite(mc.values).all()
    assert (mc.values > 0).all()

    mc_boot = port.monte_carlo(horizon_days=15, n_paths=50, model="BOOT", seed=123)
    assert mc_boot.shape == (15, 50)
    assert np.isfinite(mc_boot.values).all()
    assert (mc_boot.values > 0).all()
