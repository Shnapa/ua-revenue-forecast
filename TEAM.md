# Як підключити свою модель

Усі моделі оцінюються однією функцією `evaluate_model` з [harness.py](harness.py). Вона сама ділить дані на F1/F2, ховає відповідь від моделі й рахує MAE_log, WAPE, Bias, Skill на `all` і `clean`. Свої метрики рахувати не треба.

**Головний ноутбук не редагуйте**, інакше будуть конфлікти в git. Працюйте у своєму файлі: `stat_models.ipynb` (Роман) або `ensemble.ipynb` (Христя). Під час інтеграції Ірина перенесе код у ноутбук.

## Запуск

```bash
git pull
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```python
from harness import *
panel = load_panel()          # 602 041 рядок, сама завантажиться з Hugging Face
```

## Контракт

Модель — це одна функція:

```python
def fit_predict(train: pl.DataFrame, test: pl.DataFrame) -> np.ndarray:
    ...
    return z_hat   # прогноз log1p(дохід наступного року), по одному на кожен рядок test, у тому ж порядку
```

- `train` — лише роки до тестового. F1: ціль 2022 → тест 2023. F2: ціль 2022–2023 → тест 2024.
- У `test` немає `z_next`, `dz_next`, `y_next`, `form_next`: харнес їх прибирає.
- Прогноз має бути без NaN. Якщо для рядка нема даних, підставте `z_t` (прогноз N1).

```python
metrics, preds = evaluate_model("MA2", fit_predict, panel)
summary_table(metrics)                       # середнє по F1/F2 і чи працює модель
```

Модель «працює», якщо `Skill > 0` і в F1, і в F2, тобто вона точніша за N1 (Persistence).
Для порівняння: N1 має середній MAE_log 0,966, LightGBM (M3) — 1,150.

Корисні колонки рядка: `z_t` (log1p доходу року t), `z_lag` (року t−1, буває порожнім), `y_t`, `form`, `kved_section`, `obl`. Фінансові ознаки додає `add_model_features(df)`.

## Роман: статистичні моделі

Історія на компанію коротка: у рядку є `z_lag` і `z_t`, ще одну точку (t−2) можна приєднати з `train` за `edrpou`. Тобто максимум 3 точки на компанію.

MA(2) — це вже наша N3 (середнє `z_t` і `z_lag`), тож нове — це MA(3) і далі. Приклад MA(3):

```python
def fit_predict_ma3(train, test):
    last = train.filter(pl.col("target_year") == train["target_year"].max())
    lag2 = last.select("edrpou", pl.col("z_lag").alias("z_lag2"))       # z року t−2
    full = test.join(lag2, on="edrpou", how="left", maintain_order="left")  # порядок рядків test зберігається
    return full.select(pl.mean_horizontal("z_t", "z_lag", "z_lag2").alias("p"))["p"].to_numpy()
```

Важливо: у кожному `join` ставте `maintain_order="left"`, інакше polars може переставити рядки, і прогнози не збігатимуться з рядками.

- SES: параметр `alpha` підбирайте **лише на train**, наприклад перебором на рядках train.
- Holt: аналогічно, `alpha` і `beta` з train. На 2–3 точках тренд дуже шумний, і це теж результат.
- ARIMA: на 3 точках не оцінюється. Достатньо 2–3 речень, чому так, у висновку.

## Христя: LightGBM із вагами і ансамбль

```python
m3_n1_metrics, m3_n1_preds = load_results(["N1", "M3"])   # готові прогнози для швидких експериментів
```

- Ваги 2022 року: `lgb.Dataset(..., weight=w)`. Для цього треба трохи розширити `LightGBMDeltaModel.fit` у своєму файлі (скопіювати клас). Варіанти: 1, 0,5, 0,25, 0. Вага 0 означає «без 2022».
- **Вагу ансамблю не можна підбирати на тесті того самого фолду.** Підбирайте її всередині train. Для F2, наприклад, навчіть M3 на цілі 2022 і підберіть вагу на 2023. Для F1 це неможливо (там один рік train), тож можна чесно написати: «вагу підібрано на F1, звітуємо F2».
- Фінальний варіант має пройти через `evaluate_model` як одна функція `fit_predict`, щоб цифри були порівнянні з рештою.

## Що здати

| Хто | До | Що |
|---|---|---|
| Роман | 20:00 | `stat_models.ipynb` з функціями `fit_predict_*` + 2–3 речення висновку |
| Христя | 21:00 | `ensemble.ipynb` з фінальною `fit_predict` ансамблю + обрані ваги й чому |

Тест на 2025 рік (`HOLDOUT_FOLD`) запускає лише Ірина, один раз, після того як конфігурацію зафіксовано.
