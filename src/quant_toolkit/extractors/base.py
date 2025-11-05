# src/quant_toolkit/extractors/base.py
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Iterable, Dict, Optional, Tuple

from quant_toolkit.io.schema import Freq
from quant_toolkit.core.timeseries import PriceSeries


_VALID_FREQS: Tuple[Freq, Freq, Freq] = ("1d", "1wk", "1mo")


def _validate_freq(freq: str) -> Freq:
    """Valida que la frecuencia sea una de las soportadas."""
    if freq not in _VALID_FREQS:
        raise ValueError(f"freq debe ser una de {_VALID_FREQS}, recibido: {freq!r}")
    # type: ignore[return-value] para contentar al type checker
    return freq  # type: ignore[return-value]


class IPriceSource(ABC):
    """
    Contrato para cualquier fuente de datos de mercado.

    Implementaciones deben:
      1) Obtener datos crudos (API/CSV/…) para un símbolo y rango temporal.
      2) Normalizar SIEMPRE con io.schema.normalize_df(...).
      3) Devolver un PriceSeries con el esquema estándar.

    Notas de contrato:
      - 'symbol' es el identificador que entiende la fuente (ticker).
      - 'start' y 'end' preferiblemente en ISO 'YYYY-MM-DD' (la fuente puede
        internamente ampliar/restringir según disponibilidad).
      - 'freq' debe ser '1d' | '1wk' | '1mo'.
      - 'currency' es la moneda de salida (si la fuente no provee, usar por defecto).
    """

    # Nombre lógico de la fuente (útil para trazabilidad)
    source_name: str = "abstract"
    # Moneda por defecto si la fuente no especifica (puedes sobrescribir en la subclase)
    default_currency: str = "USD"

    @abstractmethod
    def get_history(
        self,
        symbol: str,
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
        freq: Freq = "1d",
        currency: Optional[str] = None,
    ) -> PriceSeries:
        """
        Devuelve una serie de precios normalizada (PriceSeries) para 'symbol'.

        Obligatorio en implementaciones:
          - Validar 'freq' (usar _validate_freq).
          - Obtener datos crudos de la fuente.
          - Llamar a io.schema.normalize_df(...) con:
              symbol=..., source=self.source_name, currency=..., freq=...
          - Construir PriceSeries.from_normalized(...) y devolverlo.
        """
        ...

    def get_batch(
        self,
        symbols: Iterable[str],
        *,
        start: Optional[str] = None,
        end: Optional[str] = None,
        freq: Freq = "1d",
        currency: Optional[str] = None,
    ) -> Dict[str, PriceSeries]:
        """
        Conveniencia: obtiene N símbolos de forma secuencial usando get_history.

        Si alguna descarga falla, la excepción se propagará. Si quieres
        comportamiento tolerante (p. ej. 'skip' en errores), crea una subclase
        que sobrescriba este método y maneje excepciones por símbolo.
        """
        _validate_freq(freq)
        out: Dict[str, PriceSeries] = {}
        for s in symbols:
            out[s] = self.get_history(
                s, start=start, end=end, freq=freq, currency=currency
            )
        return out

    # Punto de extensión opcional para otras tipologías (fundamentals/FX/etc.)
    def get_other(self, *args, **kwargs):
        """
        Por defecto no implementado. Las fuentes que soporten otras tipologías
        (p. ej., fundamentales, FX, cripto) pueden sobrescribir este método.
        """
        raise NotImplementedError("Esta fuente no implementa 'get_other'.")
