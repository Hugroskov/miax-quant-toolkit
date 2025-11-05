# src/quant_toolkit/core/portfolio.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Literal
import numpy as np
import pandas as pd

from quant_toolkit.core.timeseries import PriceSeries
from quant_toolkit.sim.montecarlo import mc_gbm_portfolio, mc_bootstrap_portfolio
from quant_toolkit.io.clean import CleanPolicy, align_returns


@dataclass
class Portfolio:
    """
    Cartera simple: combina N PriceSeries con pesos y expone returns, stats,
    Monte Carlo y reportes básicos.
    """
    weights: Dict[str, float]                 # ej.: {"AAPL": 0.6, "MSFT": 0.4}
    series: Dict[str, PriceSeries]            # ej.: {"AAPL": ps_aapl, "MSFT": ps_msft}

    # ---------- utilidades internas ----------
    def _weights_vector(self, cols: list[str]) -> np.ndarray:
        w = pd.Series(self.weights, dtype=float).reindex(cols).fillna(0.0)
        total = float(w.sum())
        if total <= 0:
            raise ValueError("La suma de pesos debe ser > 0.")
        w = w / total
        return w.values

    def _aligned_returns(
        self,
        method: Literal["log","simple"]="log",
        policy: CleanPolicy | None = None
    ) -> pd.DataFrame:
        """
        Devuelve DataFrame de retornos alineados según la política.
        - inner: intersección directa de retornos (como antes)
        - left/ffill: alinea/ffillea PRECIOS (adj_close) y luego calcula retornos
        """
        if not self.series:
            raise ValueError("No hay series en la cartera.")

        # Caso sencillo: inner = intersección de returns ya existentes
        if policy is None or policy.alignment == "inner":
            ret_map = {sym: ps.returns(method=method, dropna=True) for sym, ps in self.series.items()}
            df = align_returns(ret_map, policy=None)  # inner por defecto
            if df.empty:
                raise ValueError("Sin solape temporal tras la alineación/limpieza.")
            return df

        # Para 'left' y 'ffill' trabajamos a nivel de PRECIOS
        # 1) construir mapa de precios ajustados
        price_map: dict[str, pd.Series] = {}
        for sym, ps in self.series.items():
            s = ps.data["adj_close"].astype(float).copy()
            s.name = sym
            price_map[sym] = s

        # 2) determinar índice base
        symbols = list(price_map.keys())
        base_sym = policy.base or symbols[0]
        if base_sym not in price_map:
            raise ValueError(f"Símbolo base {base_sym!r} no existe en la cartera.")
        base_index = price_map[base_sym].index

        # 3) reindex + ffill (si aplica)
        frames = []
        for sym in symbols:
            s = price_map[sym].reindex(base_index)
            if policy.alignment == "ffill":
                if policy.ffill_max_gap is None:
                    raise ValueError("ffill requiere ffill_max_gap.")
                s = s.ffill(limit=policy.ffill_max_gap)
            frames.append(s.rename(sym))

        prices = pd.concat(frames, axis=1)

        # 4) eliminar filas con NaN restantes (p.ej. primeras filas sin valor previo)
        prices = prices.dropna()
        if prices.empty:
            raise ValueError("Sin solape temporal tras reindex/ffill de precios.")

        # 5) calcular retornos a partir de precios alineados
        if method == "simple":
            rets = prices.pct_change()
        else:
            rets = np.log(prices / prices.shift(1))
        rets = rets.dropna()  # descarta la primera fila tras cambio

        if rets.empty:
            raise ValueError("No se pudieron calcular retornos tras la alineación de precios.")
        return rets


    # ---------- API pública ----------
    def returns(
        self,
        method: Literal["log","simple"]="log",
        policy: CleanPolicy | None = None
    ) -> pd.Series:
        df = self._aligned_returns(method=method, policy=policy)
        w = self._weights_vector(df.columns.tolist())
        # combinación lineal de retornos por día
        return pd.Series(df.values @ w, index=df.index, name="portfolio_return")

    def stats(self) -> dict:
        r = self.returns(method="log")
        if len(r) < 2:
            raise ValueError("No hay suficientes datos para estadísticas.")
        mu = float(r.mean())
        sigma = float(r.std(ddof=1))
        ann = 252
        out = {
            "mu_daily": mu,
            "sigma_daily": sigma,
            "mu_annual": mu * ann,
            "sigma_annual": sigma * np.sqrt(ann),
            "sharpe_daily": (mu / sigma) if sigma else np.nan,
        }
        return out

    def monte_carlo(
        self,
        *,
        horizon_days: int = 252,
        n_paths: int = 1000,
        model: Literal["GBM","BOOT"] = "GBM",
        seed: int | None = None,
        policy: CleanPolicy | None = None
    ) -> pd.DataFrame:
        """
        Devuelve un DataFrame (horizon_days x n_paths) con trayectorias de
        valor relativo de la cartera (parte de 1.0), usando retornos
        alineados bajo 'policy' si se proporciona.
        """
        df = self._aligned_returns(method="log", policy=policy)
        w = {c: float(self.weights.get(c, 0.0)) for c in df.columns}
        if model == "GBM":
            return mc_gbm_portfolio(df, w, horizon_days=horizon_days, n_paths=n_paths, seed=seed)
        elif model == "BOOT":
            return mc_bootstrap_portfolio(df, w, horizon_days=horizon_days, n_paths=n_paths, seed=seed)
        else:
            raise ValueError("model debe ser 'GBM' o 'BOOT'.")

    def report(self) -> str:
        s = self.stats()
        weights_norm = (pd.Series(self.weights, dtype=float) /
                        max(1e-12, float(np.sum(list(self.weights.values()))))).to_dict()
        lines = [
            "# Portfolio report",
            "",
            "## Weights (normalized)",
            f"{weights_norm}",
            "",
            "## Stats (log returns, ~252d/year)",
            f"- mu_daily: {s['mu_daily']:.6f}",
            f"- sigma_daily: {s['sigma_daily']:.6f}",
            f"- mu_annual: {s['mu_annual']:.4f}",
            f"- sigma_annual: {s['sigma_annual']:.4f}",
            f"- sharpe_daily (no rf): {s['sharpe_daily']:.3f}",
            "",
            "## Warnings / Checks",
            "- Revisa monedas de las series (mezclar USD/EUR sin FX ajusta mal).",
            "- Comprueba huecos de datos y periodos con poco solape.",
            "- Asegura que 'adj_close' esté correctamente ajustado entre fuentes.",
        ]
        return "\n".join(lines)

    def plots_report(
        self,
        *,
        show_hist: bool = True,
        fanchart: bool = True,
        model: str = "GBM",
        horizon_days: int = 252,
        n_paths: int = 1000,
        seed: int | None = None,
        policy: CleanPolicy | None = None
    ) -> None:
        """
        1) Curva de equity histórica (cartera)
        2) Histograma de retornos diarios (opcional)
        3) Fan-chart Monte Carlo (percentiles 5-25-50-75-95) (opcional)
        """
        import matplotlib.pyplot as plt
        import numpy as np

        # 1) Equity curve histórica
        r = self.returns(method="log", policy=policy)
        equity = (1.0 + r).cumprod()
        plt.figure()
        equity.plot(title="Portfolio Equity Curve")
        plt.xlabel("Date"); plt.ylabel("Value (rel.)")
        plt.tight_layout()
        plt.show()

        # 2) Histograma de retornos
        if show_hist:
            plt.figure()
            r.hist(bins=40)
            plt.title("Portfolio Daily Returns Histogram")
            plt.xlabel("Return"); plt.ylabel("Count")
            plt.tight_layout()
            plt.show()

        # 3) Fan-chart Monte Carlo
        if fanchart:
            paths = self.monte_carlo(
                horizon_days=horizon_days,
                n_paths=n_paths,
                model=model.upper(),
                seed=seed,
                policy=policy,
            )  # DataFrame (H x P), índice: 1..H

            # percentiles por día
            perc = np.percentile(paths.values, [5, 25, 50, 75, 95], axis=1)  # shape: (5, H)
            p5, p25, p50, p75, p95 = perc

            x = paths.index.values
            plt.figure()
            # bandas
            plt.fill_between(x, p25, p75, alpha=0.3, label="25–75%")
            plt.fill_between(x, p5, p95, alpha=0.15, label="5–95%")
            # mediana
            plt.plot(x, p50, label="Median")
            plt.title(f"Monte Carlo Fan-Chart ({model.upper()}, {horizon_days}d, {n_paths} paths)")
            plt.xlabel("Day"); plt.ylabel("Relative value")
            plt.legend()
            plt.tight_layout()
            plt.show()

    def max_drawdown(self) -> dict:
        """Máxima caída desde pico calculada sobre la curva de equity.
        Nota: para retornos log, equity = exp(cumsum(r)); para simples, (1+r).cumprod().
        """
        # Usa log por defecto para coherencia con .stats()
        r = self.returns(method="log")
        if r.empty:
            return {"mdd": np.nan, "start": None, "trough": None, "recover": None}

        # Equity correctamente construida desde log-returns
        equity = np.exp(r.cumsum())

        roll_max = equity.cummax()
        drawdown = equity / roll_max - 1.0

        trough_idx = drawdown.idxmin()
        mdd = float(drawdown.loc[trough_idx])

        # fecha del pico previo
        peak_idx = equity.loc[:trough_idx].idxmax()

        # primera recuperación (equity >= pico)
        after = equity.loc[trough_idx:]
        recover_idx = after[after >= equity.loc[peak_idx]].index.min()

        return {"mdd": mdd, "start": peak_idx, "trough": trough_idx, "recover": recover_idx}
    def correlations(self) -> pd.DataFrame:
        """Matriz de correlaciones entre componentes (retornos log alineados)."""
        df = self._aligned_returns(method="log")
        return df.corr()

    def plots_report(
        self,
        *,
        model: Literal["GBM","BOOT"] = "GBM",
        horizon_days: int = 252,
        n_paths: int = 500,
        seed: int | None = None
    ) -> None:
        """
        1) Equity histórica del portfolio
        2) Fan-chart (MC percentiles 5/25/50/75/95)
        3) Histograma de retornos diarios
        """
        import matplotlib.pyplot as plt
        # 1) Equity histórica
        r = self.returns(method="log")
        equity = (1.0 + r).cumprod()
        plt.figure()
        equity.plot(title="Portfolio Equity Curve")
        plt.xlabel("Date"); plt.ylabel("Value (rel.)")
        plt.tight_layout(); plt.show()

        # 2) Fan-chart con Monte Carlo
        paths = self.monte_carlo(horizon_days=horizon_days, n_paths=n_paths, model=model, seed=seed)
        x = np.arange(1, len(paths) + 1)
        q05 = np.percentile(paths.values, 5, axis=1)
        q25 = np.percentile(paths.values, 25, axis=1)
        q50 = np.percentile(paths.values, 50, axis=1)
        q75 = np.percentile(paths.values, 75, axis=1)
        q95 = np.percentile(paths.values, 95, axis=1)

        plt.figure()
        # bandas (no fijamos colores)
        import matplotlib.pyplot as plt  # asegurar namespace
        plt.fill_between(x, q05, q95, alpha=0.15, label="P5–P95")
        plt.fill_between(x, q25, q75, alpha=0.25, label="P25–P75")
        plt.plot(x, q50, label="Median")
        plt.title(f"Monte Carlo Fan-Chart ({model}, {n_paths} paths, {horizon_days}d)")
        plt.xlabel("Days"); plt.ylabel("Relative value")
        plt.legend()
        plt.tight_layout(); plt.show()

        # 3) Histograma de retornos
        plt.figure()
        r.hist(bins=40)
        plt.title("Portfolio Daily Returns Histogram")
        plt.xlabel("Return"); plt.ylabel("Count")
        plt.tight_layout(); plt.show()