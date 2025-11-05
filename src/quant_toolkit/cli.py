# src/quant_toolkit/cli.py
import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from quant_toolkit.io.schema import normalize_df
from quant_toolkit.extractors.dummy_csv import CSVPriceSource
from quant_toolkit.extractors.alphavantage import AlphaVantageSource
from quant_toolkit.core.portfolio import Portfolio


# -------------------- helpers parsing --------------------

def parse_weights(text: str) -> Dict[str, float]:
    """
    'A=0.6,B=0.4' -> {'A':0.6,'B':0.4}
    """
    out: Dict[str, float] = {}
    if not text:
        return out
    for part in text.split(","):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    return out

def parse_list(text: str) -> List[str]:
    """
    'A,B,C' -> ['A','B','C']
    """
    return [t.strip() for t in text.split(",") if t.strip()]

def load_mapping(map_path: str | None, symbols: str | None, paths: str | None) -> Dict[str, str]:
    """
    Devuelve {symbol: csv_path}. Prioridad:
    - --map path.json  (formato: {"A":"data/a.csv","B":"data/b.csv"})
    - --symbols y --paths (listas paralelas, separadas por comas)
    """
    if map_path:
        mp = json.loads(Path(map_path).read_text(encoding="utf-8"))
        if not isinstance(mp, dict):
            raise ValueError("--map debe ser un JSON dict {symbol: path}.")
        return {str(k): str(v) for k, v in mp.items()}
    if symbols and paths:
        syms = parse_list(symbols)
        pths = parse_list(paths)
        if len(syms) != len(pths):
            raise ValueError("--symbols y --paths deben tener la misma longitud.")
        return {s: p for s, p in zip(syms, pths)}
    raise ValueError("Proporciona --map o (--symbols y --paths).")


# -------------------- subcommands --------------------

def cmd_normalize(args: argparse.Namespace) -> None:
    df_raw = pd.read_csv(args.path)
    df_norm = normalize_df(
        df_raw,
        symbol=args.symbol,
        source=args.source,
        currency=args.currency,
        freq=args.freq,
    )
    is_dtindex = isinstance(df_norm.index, pd.DatetimeIndex)
    tz_ok = is_dtindex and (df_norm.index.tz is not None)
    print(f"Index is DatetimeIndex (UTC): {bool(tz_ok)}")
    print("Columns:", list(df_norm.columns))
    print("\nHead:")
    print(df_norm.head(5))


def cmd_extract_csv(args: argparse.Namespace) -> None:
    src = CSVPriceSource({args.symbol: args.csv}, default_currency=args.currency)
    ps = src.get_history(args.symbol, start=args.start, end=args.end, freq=args.freq, currency=args.currency)
    df = ps.to_dataframe()
    print(f"Loaded symbol: {ps.symbol} from {args.csv}")
    print(f"Rows: {len(df)}, Range: {df.index.min()} → {df.index.max()}")
    print(df.head(5))


def cmd_portfolio_report(args: argparse.Namespace) -> None:
    mapping = load_mapping(args.map, args.symbols, args.paths)
    src = CSVPriceSource(mapping, default_currency=args.currency)
    series = {sym: src.get_history(sym, start=args.start, end=args.end, freq=args.freq, currency=args.currency)
              for sym in mapping.keys()}

    weights = parse_weights(args.weights) if args.weights else {sym: 1.0 for sym in mapping.keys()}
    port = Portfolio(weights=weights, series=series)
    md = port.report()
    print(md)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"\n[guardado] reporte markdown → {args.out}")


def cmd_portfolio_simulate(args: argparse.Namespace) -> None:
    mapping = load_mapping(args.map, args.symbols, args.paths)
    src = CSVPriceSource(mapping, default_currency=args.currency)
    series = {sym: src.get_history(sym, start=args.start, end=args.end, freq=args.freq, currency=args.currency)
              for sym in mapping.keys()}

    weights = parse_weights(args.weights) if args.weights else {sym: 1.0 for sym in mapping.keys()}
    port = Portfolio(weights=weights, series=series)
    paths = port.monte_carlo(
        horizon_days=args.horizon,
        n_paths=args.npaths,
        model=args.model.upper(),
        seed=args.seed
    )
    print(f"Simulated {args.npaths} paths for {args.horizon} days. Shape: {paths.shape}")
    print("Head:")
    print(paths.head())
    if args.out:
        paths.to_csv(args.out, index=True)
        print(f"\n[guardado] trayectorias MC → {args.out}")


def cmd_extract_av(args: argparse.Namespace) -> None:
    src = AlphaVantageSource(api_key=args.apikey, default_currency=args.currency)
    ps = src.get_history(
        args.symbol,
        start=args.start,
        end=args.end,
        freq=args.freq,
        currency=args.currency,
    )
    df = ps.to_dataframe()
    print(f"[AlphaVantage] Loaded {args.symbol} freq={args.freq} rows={len(df)} "
          f"range={df.index.min()} → {df.index.max()}")
    print(df.head(5))
    if args.out:
        out_path = Path(args.out)
        if out_path.suffix.lower() == ".parquet":
            df.to_parquet(out_path, index=True)
        else:
            df.to_csv(out_path, index=True)
        print(f"[guardado] {out_path}")


def cmd_extract_av_batch(args: argparse.Namespace) -> None:
    # Construye lista de símbolos
    symbols: List[str] = []
    if args.symbols:
        symbols.extend(parse_list(args.symbols))
    if args.list_file:
        lines = Path(args.list_file).read_text(encoding="utf-8").splitlines()
        symbols.extend([ln.strip() for ln in lines if ln.strip()])
    if not symbols:
        raise ValueError("Debes proporcionar --symbols o --list-file.")

    # Init fuente
    src = AlphaVantageSource(api_key=args.apikey, default_currency=args.currency)

    # Batch con backoff
    data = src.get_batch(
        symbols,
        start=args.start,
        end=args.end,
        freq=args.freq,
        currency=args.currency,
        sleep_sec=args.sleep,
        on_error=args.on_error,
        retries=args.retries,
    )

    # Guardado
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for sym, ps in data.items():
        df = ps.to_dataframe()
        if df.empty:
            continue
        out_path = out_dir / f"{sym}_{args.freq}.{args.format}"
        if args.format == "parquet":
            df.to_parquet(out_path, index=True)
        else:
            df.to_csv(out_path, index=True)
        saved += 1
        print(f"[guardado] {sym}: {out_path} ({len(df)} filas)")

    print(f"Completado. Guardados {saved}/{len(symbols)} símbolos en {out_dir}.")


# -------------------- parser --------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quant", description="Quant Toolkit CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # normalize
    p_norm = sub.add_parser("normalize", help="Normaliza un CSV al esquema estándar")
    p_norm.add_argument("--path", required=True, help="Ruta al CSV")
    p_norm.add_argument("--symbol", required=True, help="Ticker/símbolo")
    p_norm.add_argument("--source", required=True, help="Fuente (csv/yahoo/av...)")
    p_norm.add_argument("--currency", default="USD", help="Moneda (USD/EUR...)")
    p_norm.add_argument("--freq", default="1d", help="Frecuencia (1d/1wk/1mo)")
    p_norm.set_defaults(func=cmd_normalize)

    # extract-csv
    p_xcsv = sub.add_parser("extract-csv", help="Extrae 1 símbolo desde CSV y muestra información básica")
    p_xcsv.add_argument("--csv", required=True, help="Ruta al CSV")
    p_xcsv.add_argument("--symbol", required=True, help="Ticker/símbolo")
    p_xcsv.add_argument("--currency", default="USD", help="Moneda")
    p_xcsv.add_argument("--freq", default="1d", help="Frecuencia (1d/1wk/1mo)")
    p_xcsv.add_argument("--start", default=None, help="YYYY-MM-DD (opcional)")
    p_xcsv.add_argument("--end", default=None, help="YYYY-MM-DD (opcional)")
    p_xcsv.set_defaults(func=cmd_extract_csv)

    # portfolio-report
    p_prep = sub.add_parser("portfolio-report", help="Carga N símbolos (CSV) y muestra un reporte Markdown")
    p_prep.add_argument("--map", help="JSON con {symbol: csv_path}")
    p_prep.add_argument("--symbols", help="Lista 'A,B,C' (usar con --paths)")
    p_prep.add_argument("--paths", help="Lista 'a.csv,b.csv,c.csv' (usar con --symbols)")
    p_prep.add_argument("--weights", help="Pesos 'A=0.6,B=0.4' (opcional; por defecto iguales)")
    p_prep.add_argument("--currency", default="USD")
    p_prep.add_argument("--freq", default="1d")
    p_prep.add_argument("--start", default=None)
    p_prep.add_argument("--end", default=None)
    p_prep.add_argument("--out", help="Ruta .md para guardar")
    p_prep.set_defaults(func=cmd_portfolio_report)

    # portfolio-simulate
    p_psim = sub.add_parser("portfolio-simulate", help="Simula Monte Carlo de una cartera")
    p_psim.add_argument("--map", help="JSON con {symbol: csv_path}")
    p_psim.add_argument("--symbols", help="Lista 'A,B,C' (usar con --paths)")
    p_psim.add_argument("--paths", help="Lista 'a.csv,b.csv,c.csv' (usar con --symbols)")
    p_psim.add_argument("--weights", help="Pesos 'A=0.6,B=0.4' (opcional; por defecto iguales)")
    p_psim.add_argument("--currency", default="USD")
    p_psim.add_argument("--freq", default="1d")
    p_psim.add_argument("--start", default=None)
    p_psim.add_argument("--end", default=None)
    p_psim.add_argument("--model", default="GBM", choices=["GBM", "BOOT"])
    p_psim.add_argument("--horizon", type=int, default=252)
    p_psim.add_argument("--npaths", type=int, default=1000)
    p_psim.add_argument("--seed", type=int, default=None)
    p_psim.add_argument("--out", help="Ruta .csv para guardar las trayectorias")
    p_psim.set_defaults(func=cmd_portfolio_simulate)

    # extract-av (1 símbolo)
    p_av = sub.add_parser("extract-av", help="Extrae 1 símbolo desde Alpha Vantage (ajustado)")
    p_av.add_argument("--symbol", required=True, help="Ticker (ej. AAPL)")
    p_av.add_argument("--freq", default="1d", choices=["1d","1wk","1mo"])
    p_av.add_argument("--start", default=None, help="YYYY-MM-DD (opcional)")
    p_av.add_argument("--end", default=None, help="YYYY-MM-DD (opcional)")
    p_av.add_argument("--currency", default="USD", help="Moneda (por defecto USD)")
    p_av.add_argument("--apikey", default=None, help="Alpha Vantage API key (si no, usa ALPHAVANTAGE_API_KEY)")
    p_av.add_argument("--out", default=None, help="Ruta .csv/.parquet para guardar")
    p_av.set_defaults(func=cmd_extract_av)

    # extract-av-batch (varios símbolos con backoff)
    p_avb = sub.add_parser("extract-av-batch", help="Descarga varios símbolos desde Alpha Vantage con backoff")
    p_avb.add_argument("--symbols", help="Lista 'AAPL,MSFT,IBM' (opcional si usas --list-file)")
    p_avb.add_argument("--list-file", help="Fichero con un símbolo por línea")
    p_avb.add_argument("--freq", default="1d", choices=["1d","1wk","1mo"])
    p_avb.add_argument("--start", default=None)
    p_avb.add_argument("--end", default=None)
    p_avb.add_argument("--currency", default="USD")
    p_avb.add_argument("--apikey", default=None)
    p_avb.add_argument("--out-dir", required=True, help="Directorio de salida")
    p_avb.add_argument("--format", default="csv", choices=["csv","parquet"])
    p_avb.add_argument("--sleep", type=float, default=None, help="Segundos entre peticiones (default ~12)")
    p_avb.add_argument("--on_error", default="skip", choices=["skip","raise"])
    p_avb.add_argument("--retries", type=int, default=2)
    p_avb.set_defaults(func=cmd_extract_av_batch)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
