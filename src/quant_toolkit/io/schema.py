# src/quant_toolkit/io/schema.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Mapping, Iterable
import numpy as np
import pandas as pd

from quant_toolkit.io.clean import adjust_splits_inplace

# Frecuencias soportadas
Freq = Literal["1d", "1wk", "1mo"]

# Columnas estándar
REQUIRED_COLS = ["open", "high", "low", "close", "adj_close"]
OPTIONAL_COLS = [
    "volume", "currency", "symbol", "source", "freq",
    "dividend", "split_factor", "exchange"
]
STANDARD_COLS = REQUIRED_COLS + OPTIONAL_COLS


@dataclass
class SchemaConfig:
    """Parámetros de normalización."""
    tz: str = "UTC"
    default_freq: Freq = "1d"
    default_currency: str = "USD"


# Alias para mapear nombres heterogéneos de distintas fuentes
CANONICAL_ALIASES: Mapping[str, Iterable[str]] = {
    "ts":           ["ts", "time", "timestamp", "date", "datetime"],
    "open":         ["open", "o", "Open"],
    "high":         ["high", "h", "High"],
    "low":          ["low", "l", "Low"],
    "close":        ["close", "c", "Close", "price", "Price", "last"],
    "adj_close":    ["adj_close", "Adj Close", "adjusted_close", "adjclose"],
    "volume":       ["volume", "vol", "Volume"],
    "dividend":     ["dividend", "Dividends"],
    "split_factor": ["split_factor", "Stock Splits", "split", "split_ratio"],
    "exchange":     ["exchange", "Exchange"],
}


def _coalesce_column(df: pd.DataFrame, canonical: str) -> str | None:
    """Devuelve el nombre real de la columna que corresponde a 'canonical'."""
    if canonical in df.columns:
        return canonical
    for a in CANONICAL_ALIASES.get(canonical, []):
        if a in df.columns:
            return a
    return None


def _ensure_datetime_index(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    """
    Convierte a DatetimeIndex (UTC) ordenado.
    Acepta columna temporal (ts/time/date/...) o índice ya datetime.
    """
    df = df.copy()
    if isinstance(df.index, pd.DatetimeIndex):
        idx = pd.to_datetime(df.index, utc=True)
        return df.set_index(idx).sort_index()
    ts_col = _coalesce_column(df, "ts")
    if ts_col is None:
        raise ValueError("No se encontró columna temporal (p.ej., 'ts'/'time'/'date').")
    idx = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    if idx.isna().any():
        raise ValueError("Algunas fechas no se pudieron parsear a datetime.")
    df = df.drop(columns=[ts_col]).set_index(idx).sort_index()
    return df


def _cast_numeric(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    """Convierte columnas a numéricas de forma robusta."""
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def normalize_df(
    df_raw: pd.DataFrame,
    *,
    symbol: str,
    source: str,
    currency: str | None = None,
    freq: Freq | None = None,
    cfg: SchemaConfig | None = None,
) -> pd.DataFrame:
    """
    Normaliza un DataFrame crudo de cualquier fuente al esquema estándar:
    - Índice DatetimeIndex (UTC) y ordenado
    - Columnas: open, high, low, close, adj_close (+ opcionales)
    - Metadatos: currency, symbol, source, freq
    """
    cfg = cfg or SchemaConfig()
    currency = currency or cfg.default_currency
    freq = freq or cfg.default_freq

    if not isinstance(df_raw, pd.DataFrame) or df_raw.empty:
        raise ValueError("df_raw debe ser un DataFrame no vacío.")

    # 1) Índice temporal
    df = _ensure_datetime_index(df_raw, cfg.tz)

    # 2) Renombrado por alias a nombres canónicos
    rename_map = {}
    for canonical in [
        "open", "high", "low", "close", "adj_close",
        "volume", "dividend", "split_factor", "exchange"
    ]:
        found = _coalesce_column(df, canonical)
        if found is not None and found != canonical:
            rename_map[found] = canonical
    if rename_map:
        df = df.rename(columns=rename_map)

    # 3) Validación de mínimos (OHLC)
    missing = [c for c in ["open", "high", "low", "close"] if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas obligatorias: {missing} (se esperan al menos OHLC).")
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]

    # 4) Tipos numéricos
    df = _cast_numeric(df, ["open", "high", "low", "close", "adj_close",
                            "volume", "dividend", "split_factor"])

    # 5) Saneado mínimo: precios no positivos -> NaN
    for c in ["open", "high", "low", "close", "adj_close"]:
        if c in df.columns:
            df.loc[df[c] <= 0, c] = np.nan

    # 6) Ajuste automático de splits (crea/actualiza adj_close y split_factor)
    df = adjust_splits_inplace(df, price_col="close", adj_col="adj_close")

    # 7) Metadatos estándar
    df["currency"] = currency
    df["symbol"] = symbol
    df["source"] = source
    df["freq"] = freq

    # 8) Asegurar opcionales ausentes y ordenar columnas
    for c in OPTIONAL_COLS:
        if c not in df.columns:
            df[c] = np.nan

    return df[STANDARD_COLS]
