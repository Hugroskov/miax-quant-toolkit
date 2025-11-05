# src/quant_toolkit/extractors/alphavantage.py
from __future__ import annotations

import os
import time
from typing import Optional, Tuple, Dict, Iterable

import pandas as pd
import requests

from quant_toolkit.io.schema import normalize_df, Freq
from quant_toolkit.core.timeseries import PriceSeries
from .base import IPriceSource, _validate_freq

_API_URL = "https://www.alphavantage.co/query"

# Mapas de funciones/keys para AJUSTADAS y NO AJUSTADAS
_FUNC_AND_KEY_ADJ: Dict[Freq, Tuple[str, str]] = {
    "1d":  ("TIME_SERIES_DAILY_ADJUSTED",   "Time Series (Daily)"),
    "1wk": ("TIME_SERIES_WEEKLY_ADJUSTED",  "Weekly Adjusted Time Series"),
    "1mo": ("TIME_SERIES_MONTHLY_ADJUSTED", "Monthly Adjusted Time Series"),
}
_FUNC_AND_KEY_UNADJ: Dict[Freq, Tuple[str, str]] = {
    "1d":  ("TIME_SERIES_DAILY",   "Time Series (Daily)"),
    "1wk": ("TIME_SERIES_WEEKLY",  "Weekly Time Series"),
    "1mo": ("TIME_SERIES_MONTHLY", "Monthly Time Series"),
}

class AlphaVantageSource(IPriceSource):
    """
    Extractor para Alpha Vantage (acciones/ETFs).
    Intenta primero endpoints *Adjusted* y cae a *Unadjusted* si el servidor
    devuelve 'premium endpoint' o aviso equivalente.
    """
    source_name: str = "alphavantage"

    def __init__(self, api_key: Optional[str] = None, *, default_currency: str = "USD") -> None:
        self.api_key = api_key or os.getenv("ALPHAVANTAGE_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "Falta API key de Alpha Vantage. Define ALPHAVANTAGE_API_KEY o pásala en __init__."
            )
        self.default_currency = default_currency

    # -------------------- helpers internos --------------------

    def _fetch_json(self, params: dict) -> dict:
        resp = requests.get(_API_URL, params=params, timeout=30)
        resp.raise_for_status()
        js = resp.json()
        if "Error Message" in js:
            raise RuntimeError(js["Error Message"])
        # AV usa "Note" y "Information" para rate-limit/premium/avisos
        if "Note" in js:
            raise RuntimeError(js["Note"])
        if "Information" in js:
            raise RuntimeError(js["Information"])
        return js

    def _to_dataframe(self, payload: dict, data_key: str) -> pd.DataFrame:
        if data_key not in payload:
            raise RuntimeError(
                f"No se encontró la clave '{data_key}' en la respuesta. "
                f"Claves disponibles: {list(payload.keys())[:5]}"
            )
        block = payload[data_key]
        df = pd.DataFrame.from_dict(block, orient="index")
        df.index.name = "ts"
        df = df.sort_index()
        rename = {
            "1. open": "open",
            "2. high": "high",
            "3. low": "low",
            "4. close": "close",
            "5. adjusted close": "adj_close",
            "6. volume": "volume",
            "7. dividend amount": "dividend",
            "8. split coefficient": "split_factor",
        }
        df = df.rename(columns=rename)
        if "volume" not in df.columns and "5. volume" in df.columns:
            df = df.rename(columns={"5. volume": "volume"})
        return df.reset_index()

    def _call_series(self, func: str, key: str, symbol: str, *, outputsize: Optional[str] = None) -> pd.DataFrame:
        params = {"function": func, "symbol": symbol, "apikey": self.api_key}
        # Solo diario acepta outputsize
        if func in ("TIME_SERIES_DAILY_ADJUSTED", "TIME_SERIES_DAILY"):
            if outputsize in ("full", "compact"):
                params["outputsize"] = outputsize
            else:
                params["outputsize"] = "compact"
        js = self._fetch_json(params)
        return self._to_dataframe(js, key)

    # -------------------- API pública --------------------

    def get_history(
        self,
        symbol: str,
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
        freq: Freq = "1d",
        currency: Optional[str] = None,
    ) -> PriceSeries:
        freq = _validate_freq(freq)

        func_adj, key_adj = _FUNC_AND_KEY_ADJ[freq]
        func_un,  key_un  = _FUNC_AND_KEY_UNADJ[freq]

        # Decidir outputsize dinámicamente para DAILY
        outputsize = None
        if freq == "1d":
            outputsize = "compact"
            if start is not None:
                start_ts = pd.to_datetime(start, utc=True)
                now_utc = pd.Timestamp.utcnow()
                # Si el inicio está "lejos" (p.ej. >150 días), pide 'full'
                if (now_utc - start_ts).days > 150:
                    outputsize = "full"

        # 1) Intento con AJUSTADA
        try:
            df_raw = self._call_series(func_adj, key_adj, symbol, outputsize=outputsize)
        except RuntimeError as e:
            msg = str(e).lower()
            premium_or_limit = ("premium endpoint" in msg) or ("premium" in msg)
            if premium_or_limit:
                df_raw = self._call_series(func_un, key_un, symbol, outputsize=outputsize)
            else:
                raise

        # 2) Normalizar al esquema estándar
        df_norm = normalize_df(
            df_raw,
            symbol=symbol,
            source=self.source_name,
            currency=currency or self.default_currency,
            freq=freq,
        )

        # 3) Filtro temporal si procede
        if start is not None:
            df_norm = df_norm.loc[df_norm.index >= pd.to_datetime(start, utc=True)]
        if end is not None:
            df_norm = df_norm.loc[df_norm.index <= pd.to_datetime(end, utc=True)]

        # 4) Empaquetar
        return PriceSeries.from_normalized(
            df_norm,
            symbol=symbol,
            source=self.source_name,
            currency=currency or self.default_currency,
            freq=freq,
        )

    def get_batch(
        self,
        symbols: Iterable[str],
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
        freq: Freq = "1d",
        currency: Optional[str] = None,
        sleep_sec: Optional[float] = None,
        on_error: str = "skip",
        retries: int = 2,
    ) -> Dict[str, PriceSeries]:
        _validate_freq(freq)
        delay = 12.0 if sleep_sec is None else float(sleep_sec)
        out: Dict[str, PriceSeries] = {}

        # Decidir outputsize una vez (para diario)
        outputsize = None
        if freq == "1d":
            outputsize = "compact"
            if start is not None:
                start_ts = pd.to_datetime(start, utc=True)
                now_utc = pd.Timestamp.utcnow()
                if (now_utc - start_ts).days > 150:
                    outputsize = "full"

        for sym in symbols:
            sym = str(sym).strip()
            if not sym:
                continue

            attempt = 0
            while True:
                try:
                    # Reutilizamos get_history (resuelve fallback y normaliza)
                    ps = self.get_history(sym, start=start, end=end, freq=freq, currency=currency)
                    out[sym] = ps
                    break
                except Exception as e:
                    attempt += 1
                    msg = str(e)
                    transient = ("rate limit" in msg.lower()) or ("temporarily" in msg.lower()) \
                                or ("timeout" in msg.lower()) or ("timed out" in msg.lower())
                    if attempt <= retries and transient:
                        time.sleep(delay)
                        continue
                    if on_error == "skip":
                        print(f"[alphavantage][skip] {sym}: {e}")
                        break
                    else:
                        raise

            time.sleep(delay)

        return out
