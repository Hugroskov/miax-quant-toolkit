# src/quant_toolkit/extractors/dummy_csv.py
from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from quant_toolkit.core.timeseries import PriceSeries
from quant_toolkit.io.schema import normalize_df, Freq
from .base import IPriceSource, _validate_freq


class CSVPriceSource(IPriceSource):
    """
    Adaptador simple para cargar series OHLC desde ficheros CSV locales.
    Mapearás símbolo -> ruta en el constructor.

    Requisitos del CSV:
      - Debe contener una columna temporal (ts / time / date / ...)
      - Debe contener OHLC (open, high, low, close) con cualquier alias común.
      - 'Adj Close' puede no existir: se derivará de 'close'.

    Ejemplo de uso:
        src = CSVPriceSource({"TEST": "data/samples/ohlc_sample.csv"})
        ps = src.get_history("TEST", start="2024-12-01", end="2025-01-10", freq="1d")
    """

    source_name: str = "csv"

    def __init__(self, path_map: Dict[str, str], *, default_currency: str = "USD") -> None:
        self.path_map = {sym: str(Path(p)) for sym, p in path_map.items()}
        self.default_currency = default_currency

    def get_history(
        self,
        symbol: str,
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
        freq: Freq = "1d",
        currency: Optional[str] = None,
    ) -> PriceSeries:
        _validate_freq(freq)

        if symbol not in self.path_map:
            raise KeyError(f"No hay ruta CSV registrada para el símbolo: {symbol!r}")

        path = self.path_map[symbol]
        df_raw = pd.read_csv(path)

        # Normaliza al esquema estándar
        df_norm = normalize_df(
            df_raw,
            symbol=symbol,
            source=self.source_name,
            currency=currency or self.default_currency,
            freq=freq,
        )

        # Filtrado por fechas (si procede)
        if start is not None:
            df_norm = df_norm.loc[df_norm.index >= pd.to_datetime(start, utc=True)]
        if end is not None:
            df_norm = df_norm.loc[df_norm.index <= pd.to_datetime(end, utc=True)]

        # Construye la PriceSeries
        return PriceSeries.from_normalized(
            df_norm,
            symbol=symbol,
            source=self.source_name,
            currency=currency or self.default_currency,
            freq=freq,
        )


# ---- Atajos de conveniencia (opcionales) ----

def from_csv(
    path: str,
    *,
    symbol: str,
    currency: str = "USD",
    freq: Freq = "1d",
) -> PriceSeries:
    """
    Carga una única serie desde un CSV sin tener que instanciar la clase manualmente.
    """
    src = CSVPriceSource({symbol: path}, default_currency=currency)
    return src.get_history(symbol, freq=freq, currency=currency)


def from_dir(
    dir_path: str,
    mapping: Dict[str, str],
    *,
    default_currency: str = "USD",
) -> CSVPriceSource:
    """
    Crea un CSVPriceSource a partir de un directorio y un mapping símbolo->filename.
    Ej.: from_dir("data/mydir", {"AAPL": "aapl.csv", "MSFT": "msft.csv"})
    """
    base = Path(dir_path)
    path_map = {sym: str(base / fname) for sym, fname in mapping.items()}
    return CSVPriceSource(path_map, default_currency=default_currency)
