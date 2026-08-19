# R-Predic — Detección de Fraude con Red Neuronal + Shiny

Pipeline completo en R para detección de fraude en transacciones usando **RSNNS (MLP)** + **Shiny App** con UI visual. Dataset: **Lead.AI v2** (100K transacciones, 1.5% fraude).

## Características

- **Modelo**: MLP 3 capas ocultas (64 → 32 → 16) con RSNNS (motor C++ nativo)
- **Baseline**: Regresión logística para comparación académica
- **Cold-start**: Feature dropout via data augmentation (30% train con features históricas=0)
- **UI**: Shiny app con semáforo visual (ROJO/AMARILLO/VERDE) + launcher `.bat` sin terminal
- **Evaluación**: AUC-ROC, AUPRC, F1, threshold óptimo, recall por buckets de chargebacks

## Estructura

```
R-Predic/
├── 00_eda.R                    # Análisis exploratorio (genera CSVs + PNGs en data/)
├── 01_preprocesamiento.R       # Encoding + FE + split 70/15/15 + balanceo → 6 CSVs + preprocesador.RData
├── 02_red_neuronal.R           # Entrena MLP + logit baseline → modelo/modelo_fraude.RData
├── 03_app.R                    # Shiny app con UI sencilla
├── run_app.bat                 # Launcher: doble clic abre en navegador
├── test_pred.r                 # Benchmark velocidad predicción
├── planR.md                    # Documentación técnica completa
├── data/                       # Outputs preprocesamiento + EDA
└── modelo/                     # Modelo entrenado + gráficos (ROC, PR, F1 vs threshold)
```

## Quick Start

```bash
# 1. Instalar paquetes R necesarios
# En R console:
paquetes <- c("caret", "pROC", "PRROC", "tidyverse")
for (p in paquetes) if (!requireNamespace(p, quietly=TRUE)) install.packages(p)

# 2. Ejecutar pipeline completo
source("00_eda.R")              # Opcional: genera EDA en data/
source("01_preprocesamiento.R") # Genera data/*.csv + data/preprocesador.RData
source("02_red_neuronal.R")     # Entrena modelo → modelo/modelo_fraude.RData

# 3. Lanzar app (sin terminal)
# Doble clic en run_app.bat
# O en R: shiny::runApp("03_app.R", launch.browser=TRUE)
```

## Métricas Objetivo

| Métrica | Logit (mín) | MLP (mín) | MLP (ideal) |
|---------|-------------|-----------|-------------|
| AUC-ROC (completo) | > 0.75 | > 0.85 | > 0.95 |
| AUC-ROC (cold-start) | > 0.65 | > 0.75 | > 0.85 |
| Recall | > 0.70 | > 0.80 | > 0.90 |
| F1-Score | > 0.60 | > 0.70 | > 0.85 |
| Degradación cold-start | — | < 15% | < 10% |

## Dataset

- **Archivo**: `leadai_fraud_v2.csv` (100K × 21, 1.5% fraude)
- **Features**: 20 (numéricas, categóricas, binarias) + target `risk_label`
- **Tasa 1.5%**: Realista para e-commerce/fintech Latam (Juniper Research 2023, AMI 2023)

## Innovaciones Técnicas

1. **Feature dropout via data augmentation**: RSNNS no tiene dropout nativo → generamos 30% copias de train con features históricas en 0
2. **Baseline logístico**: Comparación justa (mismo preprocesamiento, train, test) para demostrar ganancia no-lineal del MLP
3. **Cold-start eval**: Métricas con/sin historial del cliente
4. **UI zero-terminal**: `run_app.bat` lanza Shiny en navegador con doble clic

## Requisitos

- R ≥ 4.5.0
- Paquetes: `RSNNS`, `caret`, `pROC`, `PRROC`, `tidyverse`, `shiny`, `shinythemes`
- Windows (probado en 11 x64) — `run_app.bat` asume ruta R por defecto

## Licencia

MIT