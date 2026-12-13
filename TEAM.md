# Як підключити свою модель

Усі моделі оцінюються тим самим `run_harness`, що й у ноутбуці (розділ 2.4). Його код разом із фолдами, ознаками та моделями N1–M3 зібрано в [harness.py](harness.py). Функція сама ділить дані на F1/F2 і рахує MAE_log, Skill, Bias, MdAPE, WAPE на `all` і `clean`. Свої метрики рахувати не треба.

**Головний ноутбук не редагуйте**, інакше будуть конфлікти в git. Працюйте у своєму файлі: `stat_models.ipynb` (Роман) або `ensemble.ipynb` (Христя). Під час інтеграції Ірина перенесе ваші класи в ноутбук.

## Запуск

```bash
git pull
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
```

```python
from harness import *
data = load_data()     # панель + ознаки, те саме, що `data` у ноутбуці
```

## Контракт

Модель — це клас із двома методами, як `PanelAR1` чи `LightGBMDeltaModel` у ноутбуці:

```python
class MyModel:
    def fit(self, train: pl.DataFrame) -> "MyModel":
        ...                      # вчимося тільки на train
        return self

    def predict(self, test: pl.DataFrame) -> np.ndarray:
        ...                      # z_hat = log1p(дохід наступного року), по одному на рядок test, у тому ж порядку
```

```python
results, preds, fitted = run_harness({"N1": FACTORIES["N1"], "MY": hide_targets(MyModel)}, data)
decision_table(results, "all")      # mean_MAE_log, Skill у F1/F2, works
save_results("roman", results, preds)
```

- `train`: F1 — ціль 2022, тест 2023; F2 — ціль 2022–2023, тест 2024.
- `hide_targets` прибирає з `test` колонки `z_next`, `dz_next`, `y_next` і `form_next`. Якщо модель випадково звертається до відповіді, вона впаде з помилкою.
- Прогноз має бути без NaN. Якщо для рядка немає даних, підставте `z_t` (прогноз N1).
- Модель «працює», якщо `works = True`, тобто Skill > 0 і в F1, і в F2.
- Для порівняння: N1 має mean MAE_log 0,966, M3 — 1,153.

Корисні колонки: `z_t` (log1p доходу року t), `z_lag` (року t−1, буває порожнім), `sector_growth`, `form`, `kved_section`, `obl`, `edrpou`, `t`. Повний список ознак є в `FEATURES`.

## Роман: статистичні моделі

Історія на компанію коротка: у рядку є `z_lag` і `z_t`, ще одну точку (t−2) можна взяти з `train` за `edrpou`. Тобто максимум 3 точки на компанію. MA(2) уже є: це наша N3. Нове починається з MA(3):

```python
class MA3:
    def fit(self, train):
        last = train.filter(pl.col("t") == train["t"].max())
        self.lag2_ = last.select("edrpou", pl.col("z_lag").alias("z_lag2"))   # z року t−2 для тесту
        return self

    def predict(self, test):
        full = test.join(self.lag2_, on="edrpou", how="left", maintain_order="left")
        return full.select(pl.mean_horizontal("z_t", "z_lag", "z_lag2").alias("p"))["p"].to_numpy()
```

Перевірено: MA(3) має Skill −0,16 у F1 і −0,21 у F2.

- У кожному `join` ставте `maintain_order="left"`, інакше polars може переставити рядки.
- SES: `alpha` підбирайте **лише на train**, наприклад перебором alpha на рядках train за MAE до `z_next`.
- Holt: аналогічно, `alpha` і `beta` з train. На 2–3 точках тренд дуже шумний, і це теж результат.
- ARIMA: на 3 точках не оцінюється. Достатньо 2–3 речень, чому так, у висновку.

## Христя: LightGBM із вагами і ансамбль

Готові прогнози N1–M3 для швидких експериментів: `results, preds = load_results("baselines")`. Колонки `N1`…`M3` у `preds` містять прогнози, `fold` позначає фолд.

- **Ваги 2022 року.** Успадкуйте `LightGBMDeltaModel` і передайте `weight=` в `lgb.Dataset` у `_dataset`. Вага рядка залежить від `t` (рядки з `t == 2021`, тобто ціль 2022). Варіанти: 1, 0,5, 0,25, 0. Вага 0 означає «без 2022». Для довідки: навчання лише на 2023 уже дає у F2 0,882 (розділ 4 ноутбука).
- **Ансамбль.** Клас, який у `fit` навчає M3, а в `predict` повертає `w * z_t + (1 − w) * M3`.
- **Вагу ансамблю `w` не можна підбирати на тесті того самого фолду**, бо це data leakage. Підбирайте її всередині train: M3 уже має внутрішню валідацію на 10% компаній (`valid_share`), на ній і можна підібрати `w`. Інший чесний варіант — підібрати `w` на F1 і звітувати тільки F2.
- Фінальний варіант має пройти через `run_harness`, щоб цифри були порівнянні з рештою.

## Що здати

| Хто | До | Що |
|---|---|---|
| Роман | 20:00 | `stat_models.ipynb` з класами моделей + `decision_table` + 2–3 речення висновку |
| Христя | 21:00 | `ensemble.ipynb` з фінальним класом ансамблю + обрані ваги й чому |

Закомітьте свій ноутбук (`git add stat_models.ipynb` або `ensemble.ipynb`) і запуште. Файли з `out/` у git не потрапляють.

Тест на 2025 рік запускає лише Ірина, один раз, після того як конфігурацію зафіксовано.
