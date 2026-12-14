# Forecasting next-year revenue of Ukrainian companies

**Authors:** Roman Pavlosiuk ([gllekkoff](https://github.com/gllekkoff)), Iryna Denysova ([Shnapa](https://github.com/Shnapa)) and Khrystyna Korets ([hkorets](https://github.com/hkorets)). Khrystyna's commits appear in the history as "Your Name".

The project forecasts the net revenue (line 2000) of every Ukrainian company one year ahead from its annual financial statements. All work is in [ua_revenue_forecast.ipynb](ua_revenue_forecast.ipynb).

## Notebook

| Section | Content |
|---|---|
| 0. Goal and data | target, population, deflation, loading the panel |
| 1. EDA and preprocessing | coverage, distributions, anomaly flags |
| 2. Validation | expanding-window folds, metrics, features, harness, leakage checks |
| 3. Baselines | naive models N1-N3 and regressions and LightGBM M1-M3 through one harness, decision table, LightGBM (M3) deep dive, segments |
| 4. Bridge to optimization | GroupKFold, rolling window, expm1 bias, next steps |
| 5. Classical statistical models | moving average, SES, Holt, damped Holt, pooled ARIMA (S1-S5) |
| 6. Time weights and ensemble | LightGBM with down-weighted 2022, ensemble E1 of persistence (N1) and LightGBM |
| 7. All models in one table | 15 models, decision table, actual vs forecast, totals by sector |
| 8. Final 2025 holdout | pre-registered rule, all models refit on 2022-2024 and tested on 2025 |
| 9. Conclusions | what works, what does not, what next |

Shared code for the models and the evaluation is in [harness.py](harness.py); [stat_models.ipynb](stat_models.ipynb) and [ensemble.ipynb](ensemble.ipynb) are the working notebooks for sections 5 and 6.

Raw XML files are not parsed during a normal run. The notebook reads the published panel and the holdout file `out/holdout_2025.parquet`.

## Data

- Source: ["Financial statements of enterprises (annual)"](https://data.gov.ua/dataset/6456ef0c-985c-4bb7-bf9d-16831161b416), State Statistics Service of Ukraine.
- `panel_v1.parquet` has 602,041 rows for 267,960 companies, target years 2022-2024.
- Revenue is in real 2021 prices; the model scale is `z = log1p(y)`.
- The 2025 file is the holdout: it is read only in section 8. `holdout_2025.py` builds it from the data.gov.ua archives with the same parsing and deflation code (2025 annual average CPI 1.127, from secondary sources; to be verified against Derzhstat).
- The panel is published at [Shnnapka/fin-zvit-ua](https://huggingface.co/datasets/Shnnapka/fin-zvit-ua).

## Running locally

Requirements: Python 3.12 and about 4 GB of free RAM. A full run takes about 10-15 minutes on a laptop CPU, most of it LightGBM.

```bash
cd ua-revenue-forecast
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook ua_revenue_forecast.ipynb
```

Before the first run build the holdout (downloads about 1 GB of archives into `raw/`):

```bash
python holdout_2025.py
```

Then use **Kernel > Restart Kernel and Run All Cells**. On the first run the notebook downloads `panel/panel_v1.parquet` from Hugging Face (no token needed) and caches it in `out/panel_v1.parquet`. All result tables are also written to `out/`.

On macOS LightGBM needs OpenMP: `brew install libomp`.

In Google Colab, upload the notebook together with `requirements.txt` to `/content` and run all cells; missing packages are installed automatically.

## Validation

| Fold | Train (target year) | Test (target year) |
|---|---|---|
| F1 | 2022 | 2023 |
| F2 | 2022-2023 | 2024 |
| Holdout | 2022-2024 | 2025, opened once in section 8 |

GroupKFold and a rolling window are used only as diagnostics in section 4. The decision is made on the expanding-window folds F1 and F2.

## Results

`MAE_log` on all rows (lower is better). Skill is relative to N1 persistence. Codes match the notebook: N are naive models, M regressions and LightGBM, S classical statistical models, E1 the ensemble.

| Model | F1 | F2 | Mean | 2025 holdout |
|---|---:|---:|---:|---:|
| N1 persistence | 1.026 | 0.905 | 0.966 | 0.851 |
| N2 sector drift | 1.154 | 0.916 | 1.035 | 0.870 |
| N3 two-year mean | 1.135 | 1.039 | 1.087 | 0.973 |
| M1 panel AR(1) | 1.433 | 1.131 | 1.282 | 0.970 |
| M2 Ridge | 1.519 | 1.320 | 1.419 | 1.012 |
| M3 LightGBM | 1.243 | 1.063 | 1.153 | 0.886 |
| S1 moving average (3y) | 1.195 | 1.099 | 1.147 | 1.059 |
| S2 SES | 1.029 | 0.909 | 0.969 | 0.851 |
| S3 Holt | 1.513 | 1.194 | 1.353 | 1.167 |
| S4 Holt damped | 1.052 | 0.905 | 0.979 | 0.851 |
| S5 pooled ARIMA(1,1,0) | 1.449 | 1.157 | 1.303 | 0.983 |
| **E1 ensemble: persistence + LightGBM without 2022** | **1.026** | **0.882** | **0.954** | **0.830** |

No classical model beats persistence: with 2-4 points per company SES converges to persistence and Holt extrapolates noise. Models trained with the 2022 shock as a full-weight target forecast declines in calm years; down-weighting 2022 to 0.5 or 0.25 does not help, dropping it does.

The final model is the **E1 ensemble** of persistence and LightGBM trained without 2022, chosen by a rule fixed before 2025 was opened (accept E1 only if its Skill on 2025 is above 0): Skill 0 in F1, +0.026 in F2 and **+0.025 on the 2025 holdout**. The gain is small; E1 improves large errors (WAPE 0.329 against 0.340) but its median percentage error is slightly higher than persistence (0.282 against 0.268). Persistence remains the reference and the fallback.

## License

The source data is published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
