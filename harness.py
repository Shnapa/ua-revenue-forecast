"""Спільний код проєкту для паралельної роботи команди.

Джерело істини — ua_revenue_forecast.ipynb. Цей модуль містить ту саму панель,
фолди, ознаки, моделі N1–M3 і метрики, що й ноутбук (розділ 2), плюс harness
`evaluate_model`, через який підключаються нові моделі. Під час фінальної
інтеграції код нових моделей переноситься в ноутбук.

Використання:
    from harness import *
    panel = load_panel()
    metrics, preds = evaluate_model("MA2", my_fit_predict, panel)
"""


# --------------------------------------------------------------------------
# Завантаження панелі (як у розділі 0 ноутбука)
# --------------------------------------------------------------------------
from pathlib import Path

import numpy as np
import polars as pl
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
HF_REPO = "Shnnapka/fin-zvit-ua"
PANEL_NAME = "panel_v1.parquet"


def load_panel() -> pl.DataFrame:
    """Read out/panel_v1.parquet or download it from Hugging Face; check the version."""
    OUT.mkdir(parents=True, exist_ok=True)
    local_panel = OUT / PANEL_NAME
    if local_panel.exists():
        panel = pl.read_parquet(local_panel)
    else:
        from huggingface_hub import hf_hub_download
        source = hf_hub_download(HF_REPO, f"panel/{PANEL_NAME}", repo_type="dataset", token=False)
        panel = pl.read_parquet(source)
    required = {"edrpou", "t", "target_year", "z_t", "z_lag", "z_next", "dz_next",
                "flag_units_x1000", "flag_balance_mismatch", "flag_extreme_growth",
                "flag_zero_revenue", "has_anomaly"}
    assert not required.difference(panel.columns), "panel_v1.parquet has an outdated schema"
    assert panel["target_year"].max() == 2024 and panel["target_year"].min() == 2022
    f1_lag_missing = panel.filter(pl.col("target_year") == 2022)["z_lag"].is_null().mean()
    assert f1_lag_missing < 0.20, "Outdated panel: F1 has no 2020 lag"
    return panel


# --------------------------------------------------------------------------
# Розділ 2 ноутбука: прапорці, ознаки, метрики, M2, M3, N1–N3, M1
# --------------------------------------------------------------------------
# Функції частини B: прапорці аномалій, Ridge M2, метрики та аналіз сегментів.
# 2025 рік не читається; статистики препроцесингу навчаються окремо в кожному train.

from dataclasses import dataclass
from typing import Iterable

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FOLDS = {"F1": ([2022], 2023), "F2": ([2022, 2023], 2024)}
NUMERIC_FEATURES = [
    "z_t",
    "z_lag",
    "dz_t",
    "log_assets",
    "asinh_equity",
    "leverage",
    "asset_turnover",
    "sales_margin",
    "sector_growth",
    "log_employees",
    "flag_balance_mismatch",
    "flag_extreme_growth",
]
# Ці прапорці потрібні для EDA/clean-оцінки, але не є ознаками M2:
# flag_units_x1000 використовує повтор показника зі звіту t+1;
# flag_zero_revenue є константою через умову модельної популяції y_t > 0.
EDA_ONLY_FLAGS = {"flag_units_x1000", "flag_zero_revenue"}
FUTURE_DERIVED_FEATURES = {"flag_units_x1000"}
CATEGORICAL_FEATURES = ["form", "kved_section", "obl"]
FLAG_COLUMNS = [
    "flag_units_x1000",
    "flag_balance_mismatch",
    "flag_extreme_growth",
    "flag_zero_revenue",
]
KVED_SECTIONS = [
    ("A", 1, 3), ("B", 5, 9), ("C", 10, 33), ("D", 35, 35), ("E", 36, 39),
    ("F", 41, 43), ("G", 45, 47), ("H", 49, 53), ("I", 55, 56), ("J", 58, 63),
    ("K", 64, 66), ("L", 68, 68), ("M", 69, 75), ("N", 77, 82), ("O", 84, 84),
    ("P", 85, 85), ("Q", 86, 88), ("R", 90, 93), ("S", 94, 96), ("T", 97, 98),
    ("U", 99, 99),
]


@dataclass(frozen=True)
class AnomalyThresholds:
    balance_relative_tolerance: float = 0.01
    balance_absolute_tolerance: float = 1.0
    scale_ratio_low: float = 900.0
    scale_ratio_high: float = 1100.0
    extreme_growth_factor: float = 10.0


def kved_section_expr(column: str = "kved") -> pl.Expr:
    division = pl.col(column).str.extract(r"^(\d{1,2})", 1).cast(pl.Int32, strict=False)
    result = pl.lit(None, dtype=pl.String)
    for section, low, high in reversed(KVED_SECTIONS):
        result = pl.when(division.is_between(low, high)).then(pl.lit(section)).otherwise(result)
    return result


def _factor_1000(a: str, b: str, thresholds: AnomalyThresholds) -> pl.Expr:
    """Whether non-zero columns a and b differ by approximately a factor of 1000."""
    ratio = pl.col(a).abs() / pl.col(b).abs()
    return (
        pl.col(a).is_not_null()
        & pl.col(b).is_not_null()
        & (pl.col(a) != 0)
        & (pl.col(b) != 0)
        & (
            ratio.is_between(thresholds.scale_ratio_low, thresholds.scale_ratio_high)
            | ratio.is_between(
                1 / thresholds.scale_ratio_high,
                1 / thresholds.scale_ratio_low,
            )
        )
    )


def add_anomaly_flags(
    reports: pl.DataFrame,
    thresholds: AnomalyThresholds = AnomalyThresholds(),
) -> pl.DataFrame:
    """Add reproducible flags to parsed reports before panel population filtering.

    The x1000 check compares a value in report t with the repeated previous-year
    value in report t+1.  Balance mismatch is checked on the same filing.  Extreme
    growth uses only values available in the report for year t.
    """
    required = {
        "edrpou", "year", "revenue", "revenue_prev", "assets", "assets_prev",
        "equity", "equity_prev", "lt_liab", "lt_liab_prev", "cur_liab",
        "cur_liab_prev", "net_result", "net_result_prev",
    }
    missing = required.difference(reports.columns)
    if missing:
        raise ValueError(f"reports is missing columns: {sorted(missing)}")

    repeated_variables = ["revenue", "assets", "equity", "lt_liab", "cur_liab", "net_result"]
    next_previous = reports.select(
        "edrpou",
        (pl.col("year") - 1).alias("year"),
        *[pl.col(f"{name}_prev").alias(f"next_{name}_prev") for name in repeated_variables],
    )
    out = reports.join(next_previous, on=["edrpou", "year"], how="left")

    rhs = pl.sum_horizontal("equity", "lt_liab", "cur_liab")
    balance_gap = (pl.col("assets") - rhs).abs()
    balance_tolerance = pl.max_horizontal(
        pl.lit(thresholds.balance_absolute_tolerance),
        pl.col("assets").abs() * thresholds.balance_relative_tolerance,
    )
    balance_available = pl.all_horizontal(
        pl.col("assets").is_not_null(),
        pl.col("equity").is_not_null(),
        pl.col("lt_liab").is_not_null(),
        pl.col("cur_liab").is_not_null(),
    )
    scale_checks = [
        _factor_1000(name, f"next_{name}_prev", thresholds)
        for name in repeated_variables
    ]
    growth_limit = np.log(thresholds.extreme_growth_factor)

    out = out.with_columns(
        pl.any_horizontal(scale_checks).fill_null(False).alias("flag_units_x1000"),
        (balance_available & (balance_gap > balance_tolerance))
        .fill_null(False)
        .alias("flag_balance_mismatch"),
        (
            (pl.col("revenue") > 0)
            & (pl.col("revenue_prev") > 0)
            & ((pl.col("revenue").log() - pl.col("revenue_prev").log()).abs() > growth_limit)
        )
        .fill_null(False)
        .alias("flag_extreme_growth"),
        (pl.col("revenue").fill_null(0) == 0).alias("flag_zero_revenue"),
    ).with_columns(pl.any_horizontal(FLAG_COLUMNS).alias("has_anomaly"))

    return out.drop([f"next_{name}_prev" for name in repeated_variables])


def flags_for_panel(flagged_reports: pl.DataFrame) -> pl.DataFrame:
    """Return the separate (edrpou, t) join requested by the specification."""
    return flagged_reports.select(
        "edrpou",
        pl.col("year").alias("t"),
        *FLAG_COLUMNS,
        "has_anomaly",
    ).unique(["edrpou", "t"], keep="last")


def attach_flags(panel: pl.DataFrame, flags: pl.DataFrame) -> pl.DataFrame:
    out = panel.join(flags, on=["edrpou", "t"], how="left")
    return out.with_columns(
        *[pl.col(c).fill_null(False).cast(pl.Int8) for c in FLAG_COLUMNS],
        pl.col("has_anomaly").fill_null(False),
    )


def add_model_features(df: pl.DataFrame) -> pl.DataFrame:
    """Create M2 features using information available by year t only."""
    sector = (
        df.filter(pl.col("z_lag").is_not_null())
        .with_columns((pl.col("z_t") - pl.col("z_lag")).alias("_dz_t"))
        .group_by("t", "kved_section")
        .agg(pl.col("_dz_t").median().alias("sector_growth"))
    )
    country = (
        df.filter(pl.col("z_lag").is_not_null())
        .with_columns((pl.col("z_t") - pl.col("z_lag")).alias("_dz_t"))
        .group_by("t")
        .agg(pl.col("_dz_t").median().alias("country_growth"))
    )
    out = df.join(sector, on=["t", "kved_section"], how="left").join(country, on="t", how="left")
    out = out.with_columns(
        (pl.col("z_t") - pl.col("z_lag")).alias("dz_t"),
        pl.when(pl.col("assets") >= 0).then(pl.col("assets").log1p()).alias("log_assets"),
        pl.col("equity").arcsinh().alias("asinh_equity"),
        pl.when(pl.col("assets") > 0)
        .then(((pl.col("lt_liab") + pl.col("cur_liab")) / pl.col("assets")).clip(0, 5))
        .alias("leverage"),
        pl.when(pl.col("assets") > 0).then(pl.col("y_t") / pl.col("assets")).alias("asset_turnover"),
        pl.when(pl.col("y_t") > 0)
        .then((pl.col("net_result") / pl.col("y_t")).clip(-1, 1))
        .alias("sales_margin"),
        pl.coalesce("sector_growth", "country_growth").alias("sector_growth"),
        pl.when(pl.col("employees") >= 0).then(pl.col("employees").log1p()).alias("log_employees"),
    ).drop("country_growth")
    return out


def regression_metrics(z: Iterable[float], z_hat: Iterable[float], z_n1=None) -> dict[str, float]:
    z = np.asarray(z, dtype=float)
    z_hat = np.asarray(z_hat, dtype=float)
    mae = float(np.mean(np.abs(z - z_hat)))
    y = np.expm1(np.clip(z, -50, 50))
    y_hat = np.expm1(np.clip(z_hat, -50, 50))
    positive = y > 0
    result = {
        "MAE_log": mae,
        "Bias": float(np.mean(z_hat - z)),
        "MdAPE": float(np.median(np.abs(y[positive] - y_hat[positive]) / y[positive])) if positive.any() else np.nan,
        "WAPE": float(np.sum(np.abs(y - y_hat)) / np.sum(y)) if np.sum(y) else np.nan,
        "n": int(len(z)),
    }
    if z_n1 is not None:
        n1_mae = np.mean(np.abs(z - np.asarray(z_n1, dtype=float)))
        result["Skill"] = float(1 - mae / n1_mae) if n1_mae else np.nan
    return result


class RidgeDeltaModel:
    """M2: Ridge on delta z, with train-only preprocessing."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.turnover_cap_: float | None = None
        self.pipeline_: Pipeline | None = None

    @staticmethod
    def _matrix(df: pl.DataFrame) -> np.ndarray:
        return df.select(NUMERIC_FEATURES + CATEGORICAL_FEATURES).to_numpy()

    def _cap_turnover(self, df: pl.DataFrame) -> pl.DataFrame:
        if self.turnover_cap_ is None:
            raise RuntimeError("turnover cap is not fitted")
        return df.with_columns(pl.col("asset_turnover").clip(upper_bound=self.turnover_cap_))

    def fit(self, train: pl.DataFrame) -> "RidgeDeltaModel":
        train = add_model_features(train)
        finite_turnover = train.filter(pl.col("asset_turnover").is_finite())["asset_turnover"]
        self.turnover_cap_ = float(finite_turnover.quantile(0.99)) if len(finite_turnover) else 0.0
        train = self._cap_turnover(train)
        n_num = len(NUMERIC_FEATURES)
        numeric = Pipeline([
            # F1 has no 2020 lag for any row. Keep all-empty columns as zero after
            # imputation so train and test matrices retain the same explicit schema.
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ])
        categorical = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        preprocess = ColumnTransformer([
            ("numeric", numeric, list(range(n_num))),
            ("categorical", categorical, list(range(n_num, n_num + len(CATEGORICAL_FEATURES)))),
        ])
        self.pipeline_ = Pipeline([
            ("preprocess", preprocess),
            ("ridge", Ridge(alpha=self.alpha)),
        ])
        self.pipeline_.fit(self._matrix(train), train["dz_next"].to_numpy())
        return self

    def predict(self, test: pl.DataFrame) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError("model is not fitted")
        test = self._cap_turnover(add_model_features(test))
        delta_hat = self.pipeline_.predict(self._matrix(test))
        return test["z_t"].to_numpy() + delta_hat


def group_cv_m2(
    train: pl.DataFrame,
    alphas: Iterable[float] = (0.1, 1.0, 10.0, 100.0),
    n_splits: int = 5,
) -> pl.DataFrame:
    """Leakage-safe diagnostic CV grouped by EDRPOU, entirely inside outer train."""
    groups = train["edrpou"].to_numpy()
    n_groups = len(np.unique(groups))
    n_splits = min(n_splits, n_groups)
    if n_splits < 2:
        raise ValueError("GroupKFold requires at least two companies")
    rows = []
    splitter = GroupKFold(n_splits=n_splits)
    dummy = np.zeros(train.height)
    for alpha in alphas:
        for cv_fold, (fit_idx, val_idx) in enumerate(splitter.split(dummy, groups=groups), 1):
            fit = train[fit_idx]
            val = train[val_idx]
            model = RidgeDeltaModel(alpha=alpha).fit(fit)
            z_hat = model.predict(val)
            rows.append({
                "alpha": float(alpha),
                "cv_fold": cv_fold,
                **regression_metrics(val["z_next"], z_hat, val["z_t"]),
            })
    return pl.DataFrame(rows)


def evaluate_m2(panel: pl.DataFrame, alpha: float = 1.0) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    """Official expanding-window F1/F2 evaluation on all and clean rows."""
    assert panel["target_year"].max() <= 2024, "2025 holdout found"
    rows: list[dict] = []
    predictions: dict[str, pl.DataFrame] = {}
    for fold, (train_years, test_year) in FOLDS.items():
        train = panel.filter(pl.col("target_year").is_in(train_years))
        test = panel.filter(pl.col("target_year") == test_year)
        assert train["target_year"].max() < test_year
        model = RidgeDeltaModel(alpha=alpha).fit(train)
        pred = test.with_columns(pl.Series("M2", model.predict(test)))
        for population, subset in (
            ("all", pred),
            ("clean", pred.filter(~pl.col("has_anomaly"))),
        ):
            rows.append({
                "model": "M2",
                "fold": fold,
                "population": population,
                **regression_metrics(subset["z_next"], subset["M2"], subset["z_t"]),
            })
        predictions[fold] = pred
    return pl.DataFrame(rows), predictions



M3_CATEGORICAL_FEATURES = ["form", "kved_section"]


class LightGBMDeltaModel:
    """M3: LightGBM-LAD for delta z with inner company holdout and early stopping."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.best_iteration_: int | None = None
        self.turnover_cap_: float | None = None
        self.medians_: np.ndarray | None = None
        self.category_maps_: dict[str, dict[str, int]] = {}
        self.model_: lgb.Booster | None = None

    def _fit_preprocessor(self, featured: pl.DataFrame) -> None:
        finite = featured.filter(pl.col("asset_turnover").is_finite())["asset_turnover"]
        self.turnover_cap_ = float(finite.quantile(0.99)) if len(finite) else 0.0
        capped = featured.with_columns(pl.col("asset_turnover").clip(upper_bound=self.turnover_cap_))
        numeric = capped.select(NUMERIC_FEATURES).to_numpy().astype(float)
        numeric[~np.isfinite(numeric)] = np.nan
        self.medians_ = np.array([
            np.nanmedian(column) if np.isfinite(column).any() else 0.0
            for column in numeric.T
        ])
        self.category_maps_ = {}
        for column in M3_CATEGORICAL_FEATURES:
            values = sorted(str(v) for v in capped[column].drop_nulls().unique().to_list())
            self.category_maps_[column] = {value: i for i, value in enumerate(values)}

    def _matrix(self, featured: pl.DataFrame) -> np.ndarray:
        if self.turnover_cap_ is None or self.medians_ is None:
            raise RuntimeError("preprocessor is not fitted")
        capped = featured.with_columns(pl.col("asset_turnover").clip(upper_bound=self.turnover_cap_))
        numeric = capped.select(NUMERIC_FEATURES).to_numpy().astype(float)
        numeric[~np.isfinite(numeric)] = np.nan
        numeric = np.where(np.isnan(numeric), self.medians_, numeric)
        categories = []
        for column in M3_CATEGORICAL_FEATURES:
            mapping = self.category_maps_[column]
            categories.append(np.array([
                mapping.get(str(value), np.nan) if value is not None else np.nan
                for value in capped[column].to_list()
            ], dtype=float))
        return np.column_stack([numeric, *categories])

    def _params(self) -> dict:
        return {
            "objective": "regression_l1", "metric": "l1", "num_leaves": 63,
            "learning_rate": 0.05, "min_child_samples": 100,
            "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
            "seed": self.seed, "feature_fraction_seed": self.seed,
            "bagging_seed": self.seed, "deterministic": True, "verbosity": -1,
        }

    def fit(self, train: pl.DataFrame) -> "LightGBMDeltaModel":
        featured = add_model_features(train)
        valid_mask = (train["edrpou"].hash(seed=self.seed) % 10 == 0).to_numpy()
        if not valid_mask.any() or valid_mask.all():
            raise ValueError("inner validation split is empty")

        fit_part, valid_part = featured.filter(~pl.Series(valid_mask)), featured.filter(pl.Series(valid_mask))
        self._fit_preprocessor(fit_part)
        fit_set = lgb.Dataset(
            self._matrix(fit_part), label=fit_part["dz_next"].to_numpy(),
            categorical_feature=list(range(len(NUMERIC_FEATURES), len(NUMERIC_FEATURES) + len(M3_CATEGORICAL_FEATURES))),
            free_raw_data=False,
        )
        valid_set = lgb.Dataset(
            self._matrix(valid_part), label=valid_part["dz_next"].to_numpy(),
            reference=fit_set, free_raw_data=False,
        )
        early_model = lgb.train(
            self._params(), fit_set, num_boost_round=2000, valid_sets=[valid_set],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
        self.best_iteration_ = max(1, early_model.best_iteration)

        # Refit preprocessing and model on all outer-train rows only.
        self._fit_preprocessor(featured)
        full_set = lgb.Dataset(
            self._matrix(featured), label=featured["dz_next"].to_numpy(),
            categorical_feature=list(range(len(NUMERIC_FEATURES), len(NUMERIC_FEATURES) + len(M3_CATEGORICAL_FEATURES))),
        )
        self.model_ = lgb.train(self._params(), full_set, num_boost_round=self.best_iteration_)
        return self

    def predict(self, test: pl.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("model is not fitted")
        featured = add_model_features(test)
        delta_hat = self.model_.predict(self._matrix(featured), num_iteration=self.best_iteration_)
        return test["z_t"].to_numpy() + delta_hat


def evaluate_m3(panel: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, pl.DataFrame], dict[str, int]]:
    """Official expanding-window evaluation; early stopping stays inside outer train."""
    rows, predictions, iterations = [], {}, {}
    for fold, (train_years, test_year) in FOLDS.items():
        train = panel.filter(pl.col("target_year").is_in(train_years))
        test = panel.filter(pl.col("target_year") == test_year)
        assert train["target_year"].max() < test_year
        model = LightGBMDeltaModel(seed=42).fit(train)
        pred = test.with_columns(pl.Series("M3", model.predict(test)))
        for population, subset in (("all", pred), ("clean", pred.filter(~pl.col("has_anomaly")))):
            rows.append({"model": "M3", "fold": fold, "population": population,
                         **regression_metrics(subset["z_next"], subset["M3"], subset["z_t"])})
        predictions[fold] = pred
        iterations[fold] = model.best_iteration_
    return pl.DataFrame(rows), predictions, iterations

def segment_metrics(
    predictions: pl.DataFrame,
    prediction_column: str,
    segments: Iterable[str] = ("form", "kved_section"),
) -> pl.DataFrame:
    """MAE_log and Bias by requested segments; small groups stay visible with n."""
    frames = []
    for segment in segments:
        frames.append(
            predictions.group_by(segment).agg(
                (pl.col(prediction_column) - pl.col("z_next")).abs().mean().alias("MAE_log"),
                (pl.col(prediction_column) - pl.col("z_next")).mean().alias("Bias"),
                pl.len().alias("n"),
            ).rename({segment: "segment_value"}).with_columns(
                pl.lit(segment).alias("segment"),
                pl.lit(prediction_column).alias("model"),
            )
        )
    return pl.concat(frames, how="diagonal_relaxed").select(
        "model", "segment", "segment_value", "MAE_log", "Bias", "n"
    )

def sector_growth(df):
    growth = (df.filter(pl.col('z_lag').is_not_null())
              .with_columns((pl.col('z_t') - pl.col('z_lag')).alias('dz_t')))
    by_sector = growth.group_by('t', 'kved_section').agg(pl.col('dz_t').median().alias('g_sec'))
    by_all = growth.group_by('t').agg(pl.col('dz_t').median().alias('g_all'))
    return by_sector, by_all


def predict_naive(test):
    by_sector, by_all = sector_growth(test)
    return (test.join(by_sector, on=['t', 'kved_section'], how='left')
            .join(by_all, on='t', how='left')
            .with_columns(
                pl.col('z_t').alias('N1'),
                (pl.col('z_t') + pl.coalesce('g_sec', 'g_all', pl.lit(0.0))).alias('N2'),
                pl.when(pl.col('z_lag').is_not_null())
                  .then((pl.col('z_t') + pl.col('z_lag')) / 2)
                  .otherwise(pl.col('z_t')).alias('N3'),
            ))


def fit_m1(train):
    return sm.OLS(train['z_next'].to_numpy(), sm.add_constant(train['z_t'].to_numpy())).fit()


def predict_m1(model, test):
    return model.predict(sm.add_constant(test['z_t'].to_numpy()))


MODELS = ['N1', 'N2', 'N3', 'M1', 'M2', 'M3']


def evaluate_six_models(panel):
    rows, frames, iterations = [], [], {}
    for fold, (train_years, test_year) in FOLDS.items():
        train = panel.filter(pl.col('target_year').is_in(train_years))
        test = panel.filter(pl.col('target_year') == test_year)
        assert train['target_year'].max() < test_year

        pred = predict_naive(test)
        pred = pred.with_columns(pl.Series('M1', predict_m1(fit_m1(train), pred)))
        m2 = RidgeDeltaModel(alpha=1.0).fit(train)
        pred = pred.with_columns(pl.Series('M2', m2.predict(test)))
        m3 = LightGBMDeltaModel(seed=42).fit(train)
        pred = pred.with_columns(pl.Series('M3', m3.predict(test)), pl.lit(fold).alias('fold'))
        iterations[fold] = m3.best_iteration_
        frames.append(pred)

        for population, subset in (
            ('all', pred),
            ('clean', pred.filter(~pl.col('has_anomaly'))),
        ):
            for model in MODELS:
                rows.append({'population': population, 'model': model, 'fold': fold,
                             **regression_metrics(subset['z_next'], subset[model], subset['N1'])})
    return pl.DataFrame(rows), pl.concat(frames, how='vertical_relaxed'), iterations


# --------------------------------------------------------------------------
# HARNESS для нових моделей (Учасники 1 і 2)
# --------------------------------------------------------------------------
# Контракт моделі:
#     fit_predict(train: pl.DataFrame, test: pl.DataFrame) -> np.ndarray
# train містить лише цільові роки до test (expanding window), test — один рік.
# Функція повертає прогноз z_hat = log1p(дохід наступного року) для КОЖНОГО рядка
# test у тому самому порядку. Колонки z_next і dz_next у test використовувати
# заборонено: harness їх прибирає, щоб це було неможливо зробити випадково.

from typing import Callable

FitPredict = Callable[[pl.DataFrame, pl.DataFrame], np.ndarray]

# Колонки test, що містять відповідь або обчислені з t+1.
TARGET_COLUMNS = ["z_next", "dz_next", "y_next", "form_next", *sorted(FUTURE_DERIVED_FEATURES)]

# Фінальний тест. Запускати ОДИН раз, після фіксації конфігурації моделей.
HOLDOUT_FOLD = {"H2025": ([2022, 2023, 2024], 2025)}

PRED_KEY_COLUMNS = ["edrpou", "t", "target_year", "z_t", "z_next", "y_t",
                    "has_anomaly", "form", "kved_section"]


def _split(panel: pl.DataFrame, train_years: list[int], test_year: int):
    train = panel.filter(pl.col("target_year").is_in(train_years))
    test = panel.filter(pl.col("target_year") == test_year)
    assert train.height and test.height, f"empty split for test year {test_year}"
    assert train["target_year"].max() < test_year, "train contains test or future years"
    return train, test


def evaluate_model(
    name: str,
    fit_predict: FitPredict,
    panel: pl.DataFrame,
    folds: dict = FOLDS,
    allow_holdout: bool = False,
    save: bool = True,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Оцінити модель на F1/F2 однаково для всіх: all і clean, Skill відносно N1.

    Повертає (metrics, predictions). metrics — по рядку на (population, fold);
    predictions — прогнози в довгому форматі (model, fold, edrpou, t, z_hat, ...).
    """
    if not allow_holdout:
        assert panel["target_year"].max() <= 2024, "2025 holdout found: use allow_holdout=True only for the final test"
        assert all(test_year <= 2024 for _, test_year in folds.values()), "holdout fold requested"
    rows, frames = [], []
    for fold, (train_years, test_year) in folds.items():
        train, test = _split(panel, train_years, test_year)
        hidden = [c for c in TARGET_COLUMNS if c in test.columns]
        z_hat = np.asarray(fit_predict(train, test.drop(hidden)), dtype=float).ravel()
        assert z_hat.shape == (test.height,), f"{name}/{fold}: expected {test.height} predictions, got {z_hat.shape}"
        assert np.isfinite(z_hat).all(), f"{name}/{fold}: predictions contain NaN or inf"
        pred = test.select([c for c in PRED_KEY_COLUMNS if c in test.columns]).with_columns(
            pl.Series("z_hat", z_hat), pl.lit(fold).alias("fold"), pl.lit(name).alias("model"),
        )
        frames.append(pred)
        for population, subset in (("all", pred), ("clean", pred.filter(~pl.col("has_anomaly")))):
            rows.append({"population": population, "model": name, "fold": fold,
                         **regression_metrics(subset["z_next"], subset["z_hat"], subset["z_t"])})
    metrics = pl.DataFrame(rows)
    predictions = pl.concat(frames, how="vertical_relaxed")
    if save:
        results = OUT / "results"
        results.mkdir(parents=True, exist_ok=True)
        metrics.write_parquet(results / f"{name}.metrics.parquet")
        predictions.write_parquet(results / f"{name}.preds.parquet")
    return metrics, predictions


def summary_table(metrics: pl.DataFrame) -> pl.DataFrame:
    """Загальна таблиця: середній MAE_log, WAPE, Bias по фолдах і правило відбору.

    works = Skill > 0 в усіх фолдах (модель точніша за N1 і в F1, і в F2).
    """
    return (
        metrics.group_by("population", "model").agg(
            pl.col("MAE_log").mean().alias("mean_MAE_log"),
            pl.col("WAPE").mean().alias("mean_WAPE"),
            pl.col("Bias").mean().alias("mean_Bias"),
            pl.col("Skill").min().alias("min_Skill"),
            (pl.col("Skill") > 0).all().alias("works"),
        ).sort("population", "mean_MAE_log")
    )


def load_results(names: Iterable[str] | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Зібрати всі збережені результати з out/results/ (для інтеграції)."""
    results = OUT / "results"
    files = sorted(results.glob("*.metrics.parquet"))
    if names is not None:
        wanted = set(names)
        files = [f for f in files if f.name.removesuffix(".metrics.parquet") in wanted]
    metrics = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    preds = pl.concat([pl.read_parquet(str(f).replace(".metrics.", ".preds."))
                       for f in files], how="diagonal_relaxed")
    return metrics, preds


# Наявні моделі N1–N3, M1–M3 у тому самому контракті (для звірки й ансамблів).
def fit_predict_n1(train, test):
    return test["z_t"].to_numpy()


def fit_predict_n2(train, test):
    return predict_naive(test)["N2"].to_numpy()


def fit_predict_n3(train, test):
    return predict_naive(test)["N3"].to_numpy()


def fit_predict_m1(train, test):
    return predict_m1(fit_m1(train), test)


def fit_predict_m2(train, test):
    return RidgeDeltaModel(alpha=1.0).fit(train).predict(test)


def fit_predict_m3(train, test):
    return LightGBMDeltaModel(seed=42).fit(train).predict(test)


BASELINES: dict[str, FitPredict] = {
    "N1": fit_predict_n1, "N2": fit_predict_n2, "N3": fit_predict_n3,
    "M1": fit_predict_m1, "M2": fit_predict_m2, "M3": fit_predict_m3,
}
