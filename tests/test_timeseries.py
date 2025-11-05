import pandas as pd
from pathlib import Path
from quant_toolkit.io.schema import normalize_df

def _load_sample(name: str) -> pd.DataFrame:
    here = Path(__file__).resolve().parent
    csv_path = here.parent / "data" / "samples" / name
    return pd.read_csv(csv_path)

def test_normalize_basic_csv():
    df_raw = _load_sample("ohlc_sample.csv")
    df = normalize_df(df_raw, symbol="TEST", source="csv", currency="USD", freq="1d")

    # Índice datetime UTC y ordenado
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.tz is not None
    assert df.index.is_monotonic_increasing

    # Columnas obligatorias presentes
    for c in ["open", "high", "low", "close", "adj_close"]:
        assert c in df.columns

    # adj_close creado a partir de close si no existe
    pd.testing.assert_series_equal(df["adj_close"], df["close"], check_names=False)

def test_alias_mixed_headers():
    df_raw = _load_sample("ohlc_sample_mixed.csv")
    df = normalize_df(df_raw, symbol="AAPL", source="mixed", currency="USD", freq="1d")

    # Debe reconocer alias 'time' y 'Adj Close'
    assert isinstance(df.index, pd.DatetimeIndex)
    assert "adj_close" in df.columns
    assert "open" in df.columns and "close" in df.columns
