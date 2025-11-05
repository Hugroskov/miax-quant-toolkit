from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Iterable, Optional
import numpy as np
import pandas as pd

AlignMode = Literal["inner", "left", "ffill"]

@dataclass
class CleanPolicy:
    """
    Política de alineación/limpieza para series (aplicada sobre retornos o precios).
    - alignment: 'inner' = intersección (por defecto), 'left' = reindex a base,
                 'ffill' = reindex a base y forward-fill con límite.
    - base: símbolo base (solo 'left'/'ffill'); si None, se usa el primero por orden.
    - ffill_max_gap: límite de ffill consecutivo (en nº de pasos del índice).
    - winsorize_pct: (lo, hi) percentiles para recorte en cols numéricas (0–1). Ej.: (0.01, 0.99)
    """
    alignment: AlignMode = "inner"
    base: Optional[str] = None
    ffill_max_gap: Optional[int] = None
    winsorize_pct: Optional[tuple[float, float]] = None

def winsorize_df(df: pd.DataFrame, cols: Iterable[str], lo: float, hi: float) -> pd.DataFrame:
    """Recorta valores por percentiles en columnas numéricas."""
    df = df.copy()
    for c in cols:
        if c in df.columns:
            q_lo = df[c].quantile(lo)
            q_hi = df[c].quantile(hi)
            df[c] = df[c].clip(lower=q_lo, upper=q_hi)
    return df

def align_returns(
    returns_map: dict[str, pd.Series],
    policy: Optional[CleanPolicy] = None,
) -> pd.DataFrame:
    """
    Alinea un dict de retornos {symbol: Series} según la política.
    - inner: concat + dropna (intersección temporal)
    - left:  reindex a índice base (sin rellenar)
    - ffill: reindex y ffill(limit=ffill_max_gap), luego dropna final por filas
    """
    if not returns_map:
        raise ValueError("returns_map vacío.")
    policy = policy or CleanPolicy()

    # Orden estable de símbolos
    symbols = list(returns_map.keys())
    frames = [returns_map[s].rename(s) for s in symbols]

    if policy.alignment == "inner":
        return pd.concat(frames, axis=1).dropna()

    base_sym = policy.base or symbols[0]
    if base_sym not in returns_map:
        raise ValueError(f"Símbolo base {base_sym!r} no existe en returns_map.")
    base_index = returns_map[base_sym].index

    if policy.alignment == "left":
        df = pd.concat([r.reindex(base_index) for r in frames], axis=1)
        return df.dropna()

    if policy.alignment == "ffill":
        if policy.ffill_max_gap is None:
            raise ValueError("ffill requiere ffill_max_gap.")
        df = pd.concat([r.reindex(base_index).ffill(limit=policy.ffill_max_gap) for r in frames], axis=1)
        return df.dropna()

    raise ValueError(f"alignment desconocido: {policy.alignment!r}")


def adjust_splits_inplace(
    df: pd.DataFrame,
    *,
    price_col: str = "close",
    adj_col: str = "adj_close",
    allowed_factors = (2,3,4,5,10),
    tol: float = 0.025
) -> pd.DataFrame:
    """
    Detecta splits por saltos ~1/f y ajusta adj_col reescalando precios anteriores.
    Supone df indexado por fecha ascendente y con `price_col` numérico.
    """
    if price_col not in df.columns:
        return df

    # Asegura columnas numéricas
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")

    # Si no existe adj_close, créalo igual a close (lo ajustaremos)
    if adj_col not in df.columns:
        df[adj_col] = df[price_col].astype(float)
    else:
        df[adj_col] = pd.to_numeric(df[adj_col], errors="coerce")
        # si adj_close está vacío o copia de close, lo recalcularemos igual
        if df[adj_col].isna().all() or np.allclose(
            df[adj_col].fillna(method="ffill").fillna(method="bfill").values,
            df[price_col].fillna(method="ffill").fillna(method="bfill").values,
            equal_nan=True
        ):
            df[adj_col] = df[price_col].astype(float)

    # Detectar eventos de split por ratio entre días consecutivos
    p = df[price_col].astype(float).values
    if len(p) < 2:
        return df

    ratios = p[1:] / p[:-1]
    events = []  # (index_pos, factor)
    for i, r in enumerate(ratios, start=1):
        for f in allowed_factors:
            if abs(r - 1.0/f) <= tol:  # p[i] ≈ p[i-1]/f  → split f:1
                events.append((i, f))
                break

    if not events:
        # nada que ajustar
        return df

    # Construir factor acumulado "hacia atrás": para j < i multiplicar por f
    n = len(df)
    back_factor = np.ones(n, dtype=float)
    for i, f in events:
        back_factor[:i] *= f

    # Ajustar adj_close dividiendo por el factor acumulado
    df[adj_col] = df[price_col].astype(float) / back_factor

    # Anotar split_factor si existe la columna; si no, crearla
    if "split_factor" not in df.columns:
        df["split_factor"] = np.nan
    for i, f in events:
        # el día i es el primer día post-split
        df.iloc[i, df.columns.get_loc("split_factor")] = float(f)

    return df