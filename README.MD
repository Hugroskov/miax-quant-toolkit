# Quant Toolkit — extracción, limpieza y análisis de series bursátiles

**Objetivo.** Caja de herramientas para (1) **obtener** precios desde APIs/CSV, (2) **normalizar/limpiar** datos (incluye ajuste ligero de _splits_), y (3) **analizar** activos y carteras (retornos, riesgo, _drawdown_, correlaciones y simulaciones Monte Carlo: GBM / Bootstrap).

> Proyecto educativo. **No** constituye asesoramiento financiero.

---

## Instalación rápida

```bash
# 1) Crear y activar venv (ejemplo en macOS/Linux)
python3 -m venv tarea1
source tarea1/bin/activate

# 2) Instalar dependencias
pip install -r requirements.txt

# 3) (Opcional) clave de Alpha Vantage para extracción online
export ALPHAVANTAGE_API_KEY="TU_API_KEY"
```

---

## Estructura del repositorio

```
tarea1/
├─ data/
│  ├─ samples/                 # CSV de ejemplo
│  └─ av/                      # datos descargados de Alpha Vantage (si usas extract-av-batch)
│     ├─ AAPL_1d.csv
│     ├─ MSFT_1d.csv
│     ├─ IBM_1d.csv
│     ├─ NVDA_1d.csv
│     └─ map.json              # símbolo → ruta CSV (para portfolio-report)
├─ src/
│  └─ quant_toolkit/
│     ├─ __init__.py
│     ├─ cli.py                # línea de comandos
│     ├─ core/
│     │  ├─ timeseries.py      # PriceSeries (retornos)
│     │  └─ portfolio.py       # Portfolio (stats, MDD, MC, plots)
│     ├─ io/
│     │  ├─ schema.py          # normalización a esquema estándar
│     │  └─ clean.py           # limpieza, ajuste de splits, alineación
│     ├─ sim/
│     │  └─ montecarlo.py      # GBM / Bootstrap
│     └─ extractors/
│        ├─ base.py
│        ├─ dummy_csv.py       # lector local CSV → PriceSeries
│        └─ alphavantage.py    # API Alpha Vantage (free; con backoff)
├─ tests/
│  ├─ test_timeseries.py
│  ├─ test_portfolio.py
│  ├─ test_portfolio_extra.py
│  └─ test_clean.py
├─ requirements.txt
├─ pytest.ini
└─ README.md  (este archivo)
```

---

## Esquema de datos estándar

Todas las fuentes se convierten a este formato (índice temporal UTC):

| Columna     | Descripción                                                     |
|-------------|-----------------------------------------------------------------|
| `open`      | Apertura                                                        |
| `high`      | Máximo                                                          |
| `low`       | Mínimo                                                          |
| `close`     | Cierre                                                          |
| `adj_close` | Cierre ajustado (por _splits_; si falta se iguala a `close`)    |
| `volume`    | Volumen (si la fuente lo provee)                                |
| `currency`  | Moneda (p. ej. USD)                                             |
| `symbol`    | Ticker                                                          |
| `source`    | Origen (csv, alphavantage, etc.)                                |
| `freq`      | Frecuencia (`1d`, `1wk`, `1mo`)                                 |
| `dividend`  | Dividendo (si aplica)                                           |
| `split_factor` | Factor de split aproximado (si detectado)                    |
| `exchange`  | Mercado (si aplica)                                             |

---

## CLI: ejemplos de uso

> Todos los comandos se ejecutan con `PYTHONPATH=src python -m quant_toolkit.cli <subcomando> ...`

### 1) Normalizar un CSV local
```bash
PYTHONPATH=src python -m quant_toolkit.cli normalize   --path data/samples/ohlc_sample.csv   --symbol TEST --source csv --currency USD --freq 1d
```

### 2) Extraer de Alpha Vantage (un símbolo)
```bash
export ALPHAVANTAGE_API_KEY="TU_API_KEY"
PYTHONPATH=src python -m quant_toolkit.cli extract-av   --symbol AAPL --freq 1d --start 2024-01-01 --end 2024-03-01
```

### 3) Descarga por lotes (varios símbolos) con backoff (recomendado)
```bash
# fichero con tickers, 1 por línea
echo -e "AAPL
MSFT
IBM
NVDA" > data/symbols.txt

PYTHONPATH=src python -m quant_toolkit.cli extract-av-batch   --list-file data/symbols.txt   --freq 1d --start 2024-01-01 --end 2024-12-31   --out-dir data/av --format csv --sleep 12 --on_error skip
```

### 4) Generar reporte de cartera en Markdown
```bash
# map.json de símbolo → ruta CSV (se puede crear automáticamente)
python - <<'PY'
import json, os
syms = ["AAPL","MSFT","IBM","NVDA"]
mp = {s: f"data/av/{s}_1d.csv" for s in syms}
os.makedirs("data/av", exist_ok=True)
open("data/av/map.json","w").write(json.dumps(mp))
print("map.json ->", mp)
PY

PYTHONPATH=src python -m quant_toolkit.cli portfolio-report   --map data/av/map.json   --weights AAPL=0.4,MSFT=0.3,IBM=0.2,NVDA=0.1   --currency USD --freq 1d   --start 2024-01-01 --end 2024-12-31   --out data/av/portfolio_report.md
```

### 5) Simulación Monte Carlo y guardado de trayectorias
```bash
PYTHONPATH=src python -m quant_toolkit.cli portfolio-simulate   --symbols AAPL,MSFT --paths data/av/AAPL_1d.csv,data/av/MSFT_1d.csv   --weights AAPL=0.6,MSFT=0.4 --model GBM --horizon 60 --npaths 500 --seed 123   --out mc_paths.csv
```

---

## Uso desde Python (API mínima)

```python
import json
from quant_toolkit.extractors.dummy_csv import CSVPriceSource
from quant_toolkit.core.portfolio import Portfolio

mp = json.load(open("data/av/map.json"))
src = CSVPriceSource(mp, default_currency="USD")

series = {s: src.get_history(s, start="2024-01-01", end="2024-12-31", freq="1d") for s in mp}
port = Portfolio(weights={"AAPL":0.4,"MSFT":0.3,"IBM":0.2,"NVDA":0.1}, series=series)

print(port.stats())        # métricas básicas
print(port.max_drawdown()) # máxima caída
print(port.correlations()) # matriz de correlaciones
port.plots_report(model="GBM", horizon_days=60, n_paths=300, seed=42)
```

---

## Tests

```bash
PYTHONPATH=src pytest -q            # ejecuta solo los tests del proyecto
# (Evita ejecutar tests de paquetes del sistema)
```

---

## Notas y limitaciones

- Alpha Vantage free tiene límites de frecuencia; el subcomando `extract-av-batch` añade esperas (`--sleep`) para evitar bloqueos.
- El ajuste de _splits_ es **ligero** (consistencia `close`≈`adj_close` y factor aproximado). Para backtesting riguroso, utiliza fuentes con `adj_close` fiable.
- Si mezclas monedas (USD/EUR), necesitarás enriquecer con FX antes de combinar en cartera.
- Este repositorio es académico y no ofrece recomendaciones de inversión.

---

## Licencia / Descargo de responsabilidad

Código con fines educativos. Úsese bajo su propio criterio. No se asume responsabilidad por pérdidas derivadas del uso de estas herramientas.