from __future__ import annotations
import numpy as np
import pandas as pd


def _weights_vec(columns: list[str], weights: dict[str, float]) -> np.ndarray:
    w = pd.Series(weights, dtype=float).reindex(columns).fillna(0.0)
    total = float(w.sum())
    if total <= 0:
        raise ValueError("La suma de pesos debe ser > 0 para simular.")
    w = w / total
    return w.values


def mc_gbm_portfolio(
    returns_df: pd.DataFrame,
    weights: dict[str, float],
    *,
    horizon_days: int = 252,
    n_paths: int = 1000,
    seed: int | None = None
) -> pd.DataFrame:
    """
    Monte Carlo GBM multivariante (aprox sobre retornos log diarios).
    Estima mu y cov de returns históricos; simula shocks correlacionados y
    proyecta la cartera (parte de 1.0).
    """
    if returns_df.empty:
        raise ValueError("returns_df vacío.")
    rng = np.random.default_rng(seed)
    cols = list(returns_df.columns)
    w = _weights_vec(cols, weights)

    mu = returns_df.mean().to_numpy()
    cov = returns_df.cov().to_numpy()

    # Estabilización numérica ligera para Cholesky
    eps = 1e-12
    L = np.linalg.cholesky(cov + eps * np.eye(cov.shape[0]))

    paths = np.empty((horizon_days, n_paths), dtype=float)
    for p in range(n_paths):
        z = rng.standard_normal((horizon_days, cov.shape[0]))
        shocks = z @ L.T + mu  # shocks diarios por activo (log-returns)
        port = shocks @ w      # retorno diario de la cartera
        paths[:, p] = (1.0 + port).cumprod()
    return pd.DataFrame(paths, index=range(1, horizon_days + 1))


def mc_bootstrap_portfolio(
    returns_df: pd.DataFrame,
    weights: dict[str, float],
    *,
    horizon_days: int = 252,
    n_paths: int = 1000,
    seed: int | None = None
) -> pd.DataFrame:
    """
    Bootstrap simple de retornos históricos (con reemplazo). Mantiene
    la distribución empírica y la correlación por fila si sampleas filas completas.
    """
    if returns_df.empty:
        raise ValueError("returns_df vacío.")
    rng = np.random.default_rng(seed)
    cols = list(returns_df.columns)
    w = _weights_vec(cols, weights)

    X = returns_df.to_numpy()
    n = X.shape[0]
    paths = np.empty((horizon_days, n_paths), dtype=float)
    for p in range(n_paths):
        idx = rng.integers(0, n, size=horizon_days)
        sampled = X[idx, :]               # mantiene correlación cross-section por día
        port = sampled @ w
        paths[:, p] = (1.0 + port).cumprod()
    return pd.DataFrame(paths, index=range(1, horizon_days + 1))
