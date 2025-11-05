# src/quant_toolkit/core/timeseries.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional
import numpy as np
import pandas as pd

from quant_toolkit.io.schema import (
    normalize_df,
    Freq,               # Literal["1d","1wk","1mo"]
    REQUIRED_COLS,
)

@dataclass
class PriceSeries:
    """
    Objeto ligero que envuelve una serie de precios NORMALIZADA
    (esquema estándar) y expone utilidades básicas.
    """
    symbol: str
    source: str
    currency: str
    freq: Freq
    data: pd.DataFrame                     # index: DatetimeIndex(UTC), cols estándar
    _mu_daily: float = field(init=False, default=np.nan)
    _sigma_daily: float = field(init=False, default=np.nan)

    # ---------- constructores ----------
    @staticmethod
    def from_normalized(
        df: pd.DataFrame, *, symbol: str, source: str, currency: str, freq: Freq = "1d"
    ) -> "PriceSeries":
        """
        Construye desde un DataFrame que YA sigue el esquema estándar.
        No re-normaliza; valida lo mínimo y fija metadatos.
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("La serie debe tener DatetimeIndex.")
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Faltan columnas obligatorias: {missing}")

        df = df.sort_index().copy()
        # Forzamos metadatos coherentes con el objeto
        df["symbol"] = symbol
        df["source"] = source
        df["currency"] = currency
        df["freq"] = freq
        return PriceSeries(symbol=symbol, source=source, currency=currency, freq=freq, data=df)

    @staticmethod
    def from_raw(
        df_raw: pd.DataFrame, *, symbol: str, source: str, currency: Optional[str] = None, freq: Freq = "1d"
    ) -> "PriceSeries":
        """
        Construye desde un DataFrame crudo (sin esquema). Aplica normalize_df.
        Útil para adaptadores simples o cargas ad-hoc.
        """
        df_norm = normalize_df(
            df_raw, symbol=symbol, source=source, currency=currency or "USD", freq=freq
        )
        return PriceSeries.from_normalized(df_norm, symbol=symbol, source=source, currency=currency or "USD", freq=freq)

    # ---------- ciclo de vida ----------
    def __post_init__(self):
        # Validación mínima de esquema
        if not isinstance(self.data.index, pd.DatetimeIndex):
            raise ValueError("data debe tener DatetimeIndex.")
        miss = [c for c in REQUIRED_COLS if c not in self.data.columns]
        if miss:
            raise ValueError(f"data no cumple el esquema estándar; faltan: {miss}")
        self.data = self.data.sort_index()
        self._recalc_stats()

    # ---------- utilidades ----------
    def returns(self, *, method: Literal["log", "simple"] = "log", dropna: bool = True) -> pd.Series:
        """
        Retornos diarios sobre 'adj_close'.
        log: ln(P_t / P_{t-1})
        simple: (P_t / P_{t-1}) - 1
        """
        px = self.data["adj_close"].astype(float)
        if method == "simple":
            r = px.pct_change()
        else:
            r = np.log(px / px.shift(1))
        return r.dropna() if dropna else r

    def clean(self, *, fillna: float | None = None, dropna: bool = True) -> "PriceSeries":
        """
        Limpieza básica: opcionalmente rellena NaN en precios y/o elimina filas con NaN.
        Recalcula media y desviación tras aplicar.
        """
        df = self.data.copy()
        if fillna is not None:
            cols = ["open", "high", "low", "close", "adj_close"]
            for c in cols:
                if c in df.columns:
                    df[c] = df[c].fillna(fillna)
        if dropna:
            df = df.dropna(subset=["adj_close"])
        self.data = df
        self._recalc_stats()
        return self

    def to_dataframe(self) -> pd.DataFrame:
        """Devuelve una copia del DataFrame estándar."""
        return self.data.copy()

    # ---------- stats auto (propiedades) ----------
    def _recalc_stats(self) -> None:
        r = self.returns(dropna=True)
        if len(r) > 1:
            self._mu_daily = float(r.mean())
            self._sigma_daily = float(r.std(ddof=1))
        else:
            self._mu_daily = np.nan
            self._sigma_daily = np.nan

    @property
    def mean(self) -> float:
        """Media diaria de retornos (log) calculada automáticamente."""
        return self._mu_daily

    @property
    def std(self) -> float:
        """Desviación típica diaria de retornos (log) calculada automáticamente."""
        return self._sigma_daily
