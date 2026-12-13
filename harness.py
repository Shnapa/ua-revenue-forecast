"""Спільний код проєкту для паралельної роботи команди.

Джерело істини — ua_revenue_forecast.ipynb. Тут без змін зібрано код із розділів 2–3
ноутбука (фолди, метрики, ознаки, harness, моделі N1–M3, decision table), щоб нові
моделі можна було розробляти в окремих файлах і не конфліктувати в git.
Під час інтеграції нові класи переносяться в ноутбук і додаються в FACTORIES.

    from harness import *
    data = load_data()                      # панель + build_features
    results, preds, fitted = run_harness({"N1": FACTORIES["N1"], "MY": MyModel}, data)
    decision_table(results, "all")
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import lightgbm as lgb
import numpy as np
import polars as pl
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
HF_REPO = "Shnnapka/fin-zvit-ua"
PANEL_NAME = "panel_v1.parquet"


def load_panel() -> pl.DataFrame:
    """Розділ 0 ноутбука: out/panel_v1.parquet або завантаження з Hugging Face."""
    OUT.mkdir(parents=True, exist_ok=True)
    local_panel = OUT / PANEL_NAME
    if not local_panel.exists():
        from huggingface_hub import hf_hub_download
        panel = pl.read_parquet(hf_hub_download(HF_REPO, f"panel/{PANEL_NAME}", repo_type="dataset", token=False))
        panel.write_parquet(local_panel)
    else:
        panel = pl.read_parquet(local_panel)
    assert panel["target_year"].max() == 2024 and panel["target_year"].min() == 2022
    return panel


def load_data() -> pl.DataFrame:
    """Панель з ознаками — те саме, що змінна `data` у ноутбуці."""
    return build_features(load_panel())


# --------------------------------------------------------------------------
# Ноутбук, розділ 2.1 Фолди
# --------------------------------------------------------------------------
FOLDS = {'F1': ([2022], 2023), 'F2': ([2022, 2023], 2024)}
HOLDOUT_YEAR = 2025


def split_fold(data: pl.DataFrame, train_years: list[int], test_year: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    train = data.filter(pl.col('target_year').is_in(train_years))
    test = data.filter(pl.col('target_year') == test_year)
    assert train['target_year'].max() < test_year
    assert test['target_year'].max() < HOLDOUT_YEAR
    return train, test


# --------------------------------------------------------------------------
# Ноутбук, розділ 2.2 Метрики
# --------------------------------------------------------------------------
METRICS = ['MAE_log', 'Skill', 'Bias', 'MdAPE', 'WAPE']


def regression_metrics(z: Iterable[float], z_hat: Iterable[float], z_n1: Iterable[float]) -> dict[str, float]:
    z = np.asarray(z, dtype=float)
    z_hat = np.asarray(z_hat, dtype=float)
    z_n1 = np.asarray(z_n1, dtype=float)
    y = np.expm1(np.clip(z, -50, 50))
    y_hat = np.expm1(np.clip(z_hat, -50, 50))
    positive = y > 0
    mae = float(np.mean(np.abs(z - z_hat)))
    n1_mae = float(np.mean(np.abs(z - z_n1)))
    return {
        'MAE_log': mae,
        'Skill': 1 - mae / n1_mae if n1_mae else np.nan,
        'Bias': float(np.mean(z_hat - z)),
        'MdAPE': float(np.median(np.abs(y[positive] - y_hat[positive]) / y[positive])) if positive.any() else np.nan,
        'WAPE': float(np.sum(np.abs(y - y_hat)) / np.sum(y)) if np.sum(y) else np.nan,
        'n': int(len(z)),
    }


toy = regression_metrics([1.0, 2.0, 3.0], [1.5, 2.0, 2.0], [1.0, 1.0, 1.0])
assert np.isclose(toy['MAE_log'], 0.5) and np.isclose(toy['Skill'], 0.5) and np.isclose(toy['Bias'], -1 / 6)

# --------------------------------------------------------------------------
# Ноутбук, розділ 2.3 Ознаки
# --------------------------------------------------------------------------
NUMERIC_FEATURES = [
    'z_t', 'z_lag', 'lag_missing', 'dz_t', 'log_assets', 'asinh_equity', 'leverage',
    'asset_turnover', 'sales_margin', 'sector_growth', 'log_employees',
    'flag_balance_mismatch', 'flag_extreme_growth',
]
CATEGORICAL_FEATURES = ['form', 'kved_section', 'obl']
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMNS = {'y_next', 'z_next', 'dz_next', 'form_next', 'target_year'}
FUTURE_DERIVED_FEATURES = {'flag_units_x1000'}
EDA_ONLY_FLAGS = {'flag_units_x1000', 'flag_zero_revenue'}


def build_features(panel: pl.DataFrame) -> pl.DataFrame:
    growth = panel.with_columns((pl.col('z_t') - pl.col('z_lag')).alias('dz_t'))
    observed = growth.filter(pl.col('dz_t').is_not_null())
    by_sector = observed.group_by('t', 'kved_section').agg(pl.col('dz_t').median().alias('_sector_growth'))
    by_country = observed.group_by('t').agg(pl.col('dz_t').median().alias('_country_growth'))
    return (
        growth.join(by_sector, on=['t', 'kved_section'], how='left')
        .join(by_country, on='t', how='left')
        .with_columns(
            pl.col('z_lag').is_null().cast(pl.Int8).alias('lag_missing'),
            pl.when(pl.col('assets') >= 0).then(pl.col('assets').log1p()).alias('log_assets'),
            pl.col('equity').arcsinh().alias('asinh_equity'),
            pl.when((pl.col('assets') > 0) & (pl.col('lt_liab').is_not_null() | pl.col('cur_liab').is_not_null()))
            .then(((pl.col('lt_liab').fill_null(0) + pl.col('cur_liab').fill_null(0)) / pl.col('assets')).clip(0, 5))
            .alias('leverage'),
            pl.when(pl.col('assets') > 0).then(pl.col('y_t') / pl.col('assets')).alias('asset_turnover'),
            (pl.col('net_result') / pl.col('y_t')).clip(-1, 1).alias('sales_margin'),
            pl.coalesce('_sector_growth', '_country_growth').alias('sector_growth'),
            pl.when(pl.col('employees') >= 0).then(pl.col('employees').log1p()).alias('log_employees'),
        )
        .drop('_sector_growth', '_country_growth')
    )


# --------------------------------------------------------------------------
# Ноутбук, розділ 2.4 Harness
# --------------------------------------------------------------------------
PREDICTION_KEYS = ['edrpou', 't', 'target_year', 'form', 'kved_section', 'has_anomaly', 'z_t', 'z_next', 'y_next']


@dataclass
class RuleModel:
    rule: Callable[[pl.DataFrame], np.ndarray]

    def fit(self, train: pl.DataFrame) -> 'RuleModel':
        return self

    def predict(self, test: pl.DataFrame) -> np.ndarray:
        return np.asarray(self.rule(test), dtype=float)


def run_harness(factories: dict, data: pl.DataFrame, folds: dict = FOLDS):
    rows, frames, fitted = [], [], {}
    for fold, (train_years, test_year) in folds.items():
        train, test = split_fold(data, train_years, test_year)
        pred = test.select(PREDICTION_KEYS).with_columns(pl.lit(fold).alias('fold'))
        for name, make in factories.items():
            model = make().fit(train)
            z_hat = model.predict(test)
            assert z_hat.shape == (test.height,) and np.isfinite(z_hat).all(), f'{name} {fold}: bad forecast'
            pred = pred.with_columns(pl.Series(name, z_hat))
            fitted[name, fold] = model
        for population, subset in (('all', pred), ('clean', pred.filter(~pl.col('has_anomaly')))):
            for name in factories:
                rows.append({'model': name, 'fold': fold, 'population': population,
                             **regression_metrics(subset['z_next'], subset[name], subset['z_t'])})
        frames.append(pred)
    return pl.DataFrame(rows), pl.concat(frames, how='vertical_relaxed'), fitted


# --------------------------------------------------------------------------
# Ноутбук, розділ 3. Моделі N1–M3
# --------------------------------------------------------------------------
def naive_n1(d: pl.DataFrame) -> np.ndarray:
    return d['z_t'].to_numpy()


def naive_n2(d: pl.DataFrame) -> np.ndarray:
    return (d['z_t'] + d['sector_growth'].fill_null(0.0)).to_numpy()


def naive_n3(d: pl.DataFrame) -> np.ndarray:
    return d.select(pl.when(pl.col('z_lag').is_not_null())
                    .then((pl.col('z_t') + pl.col('z_lag')) / 2)
                    .otherwise(pl.col('z_t')).alias('n3'))['n3'].to_numpy()


class PanelAR1:
    def fit(self, train: pl.DataFrame) -> 'PanelAR1':
        self.ols_ = sm.OLS(train['z_next'].to_numpy(), sm.add_constant(train['z_t'].to_numpy())).fit()
        return self

    def predict(self, test: pl.DataFrame) -> np.ndarray:
        return self.ols_.predict(sm.add_constant(test['z_t'].to_numpy(), has_constant='add'))


def fit_turnover_cap(train: pl.DataFrame) -> float:
    finite = train.filter(pl.col('asset_turnover').is_finite())['asset_turnover']
    return float(finite.quantile(0.99)) if len(finite) else 0.0


def cap_turnover(data: pl.DataFrame, cap: float) -> pl.DataFrame:
    return data.with_columns(pl.col('asset_turnover').clip(upper_bound=cap))


class RidgeDeltaModel:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, train: pl.DataFrame) -> 'RidgeDeltaModel':
        self.turnover_cap_ = fit_turnover_cap(train)
        train = cap_turnover(train, self.turnover_cap_)
        n_num = len(NUMERIC_FEATURES)
        numeric = Pipeline([
            ('imputer', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
            ('scaler', StandardScaler()),
        ])
        categorical = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore')),
        ])
        self.pipeline_ = Pipeline([
            ('preprocess', ColumnTransformer([
                ('numeric', numeric, list(range(n_num))),
                ('categorical', categorical, list(range(n_num, len(FEATURES)))),
            ])),
            ('ridge', Ridge(alpha=self.alpha)),
        ])
        self.pipeline_.fit(train.select(FEATURES).to_numpy(), train['dz_next'].to_numpy())
        return self

    def predict(self, test: pl.DataFrame) -> np.ndarray:
        test = cap_turnover(test, self.turnover_cap_)
        return test['z_t'].to_numpy() + self.pipeline_.predict(test.select(FEATURES).to_numpy())

M3_CATEGORICAL = ['form', 'kved_section']
M3_FEATURES = NUMERIC_FEATURES + M3_CATEGORICAL


class LightGBMDeltaModel:
    def __init__(self, seed: int = 42, max_rounds: int = 2000, patience: int = 50, valid_share: int = 10):
        self.seed, self.max_rounds, self.patience, self.valid_share = seed, max_rounds, patience, valid_share

    def params(self) -> dict:
        return {
            'objective': 'regression_l1', 'metric': 'l1', 'num_leaves': 63, 'learning_rate': 0.05,
            'min_child_samples': 100, 'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1,
            'seed': self.seed, 'deterministic': True, 'num_threads': 0, 'verbosity': -1,
        }

    def _fit_encoding(self, train: pl.DataFrame) -> None:
        self.turnover_cap_ = fit_turnover_cap(train)
        self.category_maps_ = {
            column: {value: code for code, value in enumerate(sorted(train[column].drop_nulls().unique().to_list()))}
            for column in M3_CATEGORICAL
        }

    def _matrix(self, data: pl.DataFrame) -> np.ndarray:
        data = cap_turnover(data, self.turnover_cap_).with_columns(
            *[pl.col(c).replace_strict(self.category_maps_[c], default=None, return_dtype=pl.Float64)
              for c in M3_CATEGORICAL]
        )
        matrix = data.select(M3_FEATURES).cast(pl.Float64).to_numpy()
        matrix[~np.isfinite(matrix)] = np.nan
        return matrix

    def _dataset(self, data: pl.DataFrame, reference=None) -> lgb.Dataset:
        return lgb.Dataset(self._matrix(data), label=data['dz_next'].to_numpy(), feature_name=M3_FEATURES,
                           categorical_feature=M3_CATEGORICAL, reference=reference, free_raw_data=False)

    def fit(self, train: pl.DataFrame) -> 'LightGBMDeltaModel':
        is_valid = train['edrpou'].hash(seed=self.seed) % self.valid_share == 0
        inner_fit, inner_valid = train.filter(~is_valid), train.filter(is_valid)
        assert inner_fit.join(inner_valid, on='edrpou', how='semi').is_empty()
        self._fit_encoding(inner_fit)
        fit_set = self._dataset(inner_fit)
        valid_set = self._dataset(inner_valid, reference=fit_set)
        self.curve_ = {}
        early = lgb.train(self.params(), fit_set, num_boost_round=self.max_rounds,
                          valid_sets=[valid_set], valid_names=['inner_valid'],
                          callbacks=[lgb.early_stopping(self.patience, verbose=False),
                                     lgb.record_evaluation(self.curve_)])
        self.best_iteration_ = max(1, early.best_iteration)
        self.inner_n1_mae_ = float(inner_valid['dz_next'].abs().mean())

        self._fit_encoding(train)
        self.booster_ = lgb.train(self.params(), self._dataset(train), num_boost_round=self.best_iteration_)
        return self

    def predict(self, test: pl.DataFrame) -> np.ndarray:
        return test['z_t'].to_numpy() + self.booster_.predict(self._matrix(test))

# --------------------------------------------------------------------------
# Ноутбук, розділ 3.2 Фабрики моделей
# --------------------------------------------------------------------------
MODELS = ['N1', 'N2', 'N3', 'M1', 'M2', 'M3']
FACTORIES = {
    'N1': lambda: RuleModel(naive_n1),
    'N2': lambda: RuleModel(naive_n2),
    'N3': lambda: RuleModel(naive_n3),
    'M1': PanelAR1,
    'M2': lambda: RidgeDeltaModel(alpha=1.0),
    'M3': lambda: LightGBMDeltaModel(seed=42),
}


# --------------------------------------------------------------------------
# Ноутбук, розділ 3.3 Decision table
# --------------------------------------------------------------------------
def decision_table(results: pl.DataFrame, population: str) -> pl.DataFrame:
    wide = results.filter(pl.col('population') == population).pivot(
        on='fold', index='model', values=['MAE_log', 'Skill', 'Bias'])
    table = wide.with_columns(
        pl.mean_horizontal('MAE_log_F1', 'MAE_log_F2').alias('mean_MAE_log'),
        ((pl.col('Skill_F1') > 0) & (pl.col('Skill_F2') > 0)).alias('works'),
    ).sort('mean_MAE_log')
    return table.with_columns((pl.col('model') == table['model'][0]).alias('best')).select(
        'model', 'MAE_log_F1', 'MAE_log_F2', 'mean_MAE_log', 'Skill_F1', 'Skill_F2', 'Bias_F1', 'Bias_F2', 'works', 'best')


# --------------------------------------------------------------------------
# Додатки для командної роботи (у ноутбуці їх немає)
# --------------------------------------------------------------------------
def save_results(tag: str, results: pl.DataFrame, predictions: pl.DataFrame) -> None:
    """Зберегти результати run_harness в out/results/<tag>.*.parquet."""
    folder = OUT / "results"
    folder.mkdir(parents=True, exist_ok=True)
    results.write_parquet(folder / f"{tag}.results.parquet")
    predictions.write_parquet(folder / f"{tag}.preds.parquet")


def load_results(tag: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    folder = OUT / "results"
    return pl.read_parquet(folder / f"{tag}.results.parquet"), pl.read_parquet(folder / f"{tag}.preds.parquet")


def hide_targets(model_factory: Callable) -> Callable:
    """Обгортка-запобіжник: predict() отримує test без z_next/dz_next/y_next/form_next.

    Використання: run_harness({"MA3": hide_targets(MA3Model)}, data). Якщо модель
    випадково звертається до відповіді, впаде з ColumnNotFoundError.
    """
    hidden = sorted(TARGET_COLUMNS - {"target_year"})

    class Guarded:
        def __init__(self):
            self.inner = model_factory()

        def fit(self, train):
            self.inner.fit(train)
            return self

        def predict(self, test):
            return self.inner.predict(test.drop([c for c in hidden if c in test.columns]))

    return Guarded
