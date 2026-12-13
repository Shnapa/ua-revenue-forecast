"""Фінальна перевірка: збирання тестових рядків з ціллю 2025 року.

Запускати один раз, ПІСЛЯ того як конфігурацію моделей зафіксовано (див. розділ 8 ноутбука).

Код розбору XML, побудови цілі й прапорців аномалій скопійовано дослівно з ноутбука,
яким зібрано panel_v1 (коміт 56d060f, клітинки 8, 9, 11, 26, 28 і функції прапорців).
Ознаки року t = 2024 беруться зі звітів за 2024 рік (базовий зріз з Hugging Face +
пізні подання), ціль — зі звітів за 2025 рік (data.gov.ua, подані 2026-01-01..2026-11-10).

    python holdout_2025.py        # ~20-30 хв, пише out/holdout_2025.parquet
"""
import io
import re
import subprocess
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import requests
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
RAW, OUT = ROOT / "raw", ROOT / "out"
RAW.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
HF_REPO = "Shnnapka/fin-zvit-ua"
API = "https://data.gov.ua/api/3/action/resource_show"

# Ті самі ресурси, що й у SOURCES ноутбука; для 2025 — новий файл.
SOURCES = {
    2024: [("rep2024_late_current", "c58bf087-77b1-4355-9879-16d8cea35677", None)],
    2025: [("rep2025_current", "fe3f6731-8a79-463b-b3af-03811d7a0e26", None)],
}
SMALL_INCOME_CUR, SMALL_INCOME_PREV = "_3", "_4"

# Середньорічний ІСЦ (рік до попереднього). 2022–2024 — як у panel_v1.
# 2025: 112,7% (середньорічна інфляція 12,7%; VoxUkraine/вторинні джерела, звірити з ukrstat.gov.ua).
CPI_YOY = {2022: 1.202, 2023: 1.129, 2024: 1.065, 2025: 1.127}
DEFL = {2021: 1.0}
for _y in sorted(CPI_YOY):
    DEFL[_y] = DEFL[_y - 1] * CPI_YOY[_y]


def download(name, rid, rev):
    dst = RAW / f"{name}.zip"
    if dst.exists():
        zipfile.ZipFile(dst).close()
        return str(dst)
    url = requests.get(API, params={"id": rid}, timeout=60).json()["result"]["url"]
    print(f"   ↓ {name} ...", flush=True)
    subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-", "-s", "-o", str(dst), url], check=True)
    zipfile.ZipFile(dst).close()
    return str(dst)


FORM_CODES = [('S01001', 'f1'), ('S01002', 'f2'), ('S01100', 'm'), ('S01110', 'ms')]
TAG = re.compile(rb'<([A-Z0-9_]+)>([^<]*)</\1>')

def form_of(name):
    for code, form in FORM_CODES:
        if code in name:
            return form
    return None

def iter_xml(path):
    """Повертає (форма, байти XML) з архіву, зокрема із вкладених zip."""
    with zipfile.ZipFile(path) as outer:
        for ii in outer.infolist():
            n = ii.filename
            if n.lower().endswith('.zip'):
                with zipfile.ZipFile(io.BytesIO(outer.read(ii))) as inner:
                    for jj in inner.infolist():
                        f = form_of(jj.filename)
                        if f and jj.filename.lower().endswith('.xml'):
                            yield f, inner.read(jj)
            else:
                f = form_of(n)
                if f and n.lower().endswith('.xml'):
                    yield f, outer.read(ii)

def parse(b):
    """Плаский словник {тег: текст}; порожній, якщо у файлі немає XML."""
    # Файли 2022 року загортають XML у цифровий підпис, тому вирізаємо сам XML.
    s, e = b.find(b'<?xml'), b.rfind(b'</DECLAR>')
    if s < 0:
        return {}
    return {k.decode(): v.decode('utf-8', 'replace') for k, v in TAG.findall(b[s:e])}

def num(d, k):
    v = d.get(k)
    if v is None or v.strip() == '':
        return None
    try:
        return float(v.replace(',', '.'))
    except ValueError:
        return None

def diff(a, b):
    return None if a is None and b is None else (a or 0.0) - (b or 0.0)

def header(d):
    edr = (d.get('FIRM_EDRPOU') or d.get('TIN') or '').strip()
    fill = d.get('D_FILL', '')                      # DDMMYYYY -> YYYYMMDD
    fill = int(fill[4:8] + fill[2:4] + fill[0:2]) if len(fill) == 8 and fill.isdigit() else 0
    cnt = d.get('C_DOC_CNT', '')
    return {
        'edrpou': edr.zfill(8) if edr.isdigit() else edr,
        'year': int(d['PERIOD_YEAR']) if d.get('PERIOD_YEAR', '').isdigit() else None,
        'period_type': d.get('PERIOD_TYPE'),
        'd_fill': fill,
        'doc_cnt': int(cnt) if cnt.isdigit() else 0,
        'kved': (d.get('FIRM_KVED') or d.get('KVED') or '').strip() or None,
        'obl': (d.get('OBL') or d.get('C_REG') or '').strip() or None,
    }

def row(form, d):
    r = header(d)
    if form == 'f1':     # повний баланс: B = кінець року, A = початок
        r.update(assets=num(d, 'B1300'), assets_prev=num(d, 'A1300'),
                 equity=num(d, 'B1495'), equity_prev=num(d, 'A1495'),
                 lt_liab=num(d, 'B1595'), lt_liab_prev=num(d, 'A1595'),
                 cur_liab=num(d, 'B1695'), cur_liab_prev=num(d, 'A1695'),
                 n3=num(d, 'N3'))
    elif form == 'f2':   # повний звіт про фін. результати: A = поточний рік, B = попередній
        r.update(revenue=num(d, 'A2000'), revenue_prev=num(d, 'B2000'),
                 net_result=diff(num(d, 'A2350'), num(d, 'A2355')),
                 net_result_prev=diff(num(d, 'B2350'), num(d, 'B2355')))
    else:                # малі й мікро: баланс _4 = кінець, _3 = початок
        c, p = SMALL_INCOME_CUR, SMALL_INCOME_PREV
        r.update(assets=num(d, 'A1300_4'), assets_prev=num(d, 'A1300_3'),
                 equity=num(d, 'A1495_4'), equity_prev=num(d, 'A1495_3'),
                 lt_liab=num(d, 'A1595_4'), lt_liab_prev=num(d, 'A1595_3'),
                 cur_liab=num(d, 'A1695_4'), cur_liab_prev=num(d, 'A1695_3'),
                 revenue=num(d, 'B2000' + c), revenue_prev=num(d, 'B2000' + p),
                 net_result=num(d, 'B2350' + c), net_result_prev=num(d, 'B2350' + p),
                 employees=num(d, 'S_CH'))
    return r

def latest(df):
    """Один звіт на (ЄДРПОУ, рік): найпізніше подання."""
    return (df.sort(['edrpou', 'year', 'd_fill', 'doc_cnt'])
              .unique(subset=['edrpou', 'year'], keep='last', maintain_order=True))

def build_year(year):
    t0 = time.time()
    rows = {'f1': [], 'f2': [], 'm': [], 'ms': []}
    n = skipped = 0
    for name, rid, rev in SOURCES[year]:
        path = download(name, rid, rev)
        for form, b in iter_xml(path):
            d = parse(b)
            if not d:
                skipped += 1
                continue
            if d.get('PERIOD_TYPE') != '5':        # 5 = річний звіт
                continue
            rows[form].append(row(form, d))
            n += 1
            if n % 100_000 == 0:
                print(f'      {year}: read {n:,} reports ({time.time() - t0:.0f} s)', flush=True)

    dfs = {k: latest(pl.DataFrame(v, infer_schema_length=None)) for k, v in rows.items() if v}
    other = {k: df.filter(pl.col('year') != year).height for k, df in dfs.items()}
    dfs = {k: df.filter(pl.col('year') == year) for k, df in dfs.items()}
    for k in ['f1', 'f2', 'm', 'ms']:
        if k not in dfs:
            print(f'   ⚠ {year}: no reports of form {k}', flush=True)

    parts = []
    if 'f1' in dfs and 'f2' in dfs:
        full = (dfs['f1'].join(dfs['f2'].select(['edrpou', 'year', 'revenue', 'revenue_prev',
                                                 'net_result', 'net_result_prev', 'd_fill', 'kved']),
                               on=['edrpou', 'year'], how='full', coalesce=True, suffix='_f2')
                .with_columns(pl.max_horizontal('d_fill', 'd_fill_f2').alias('d_fill'),
                              pl.coalesce('kved', 'kved_f2').alias('kved'))
                .drop(['d_fill_f2', 'kved_f2']))
    else:
        full = dfs.get('f1', dfs.get('f2'))
    if full is not None:
        parts.append(full.with_columns(pl.lit('full').alias('form')))
    if 'm' in dfs:
        parts.append(dfs['m'].with_columns(pl.lit('small').alias('form')))
    if 'ms' in dfs:
        parts.append(dfs['ms'].with_columns(pl.lit('micro').alias('form')))

    allf = pl.concat(parts, how='diagonal_relaxed')
    sizes = {f: allf.filter(pl.col('form') == f).height for f in ['full', 'small', 'micro']}
    before = allf.height
    allf = latest(allf)
    print(f'✓ {year}: {allf.height:,} companies (full {sizes["full"]:,}, small {sizes["small"]:,}, '
          f'micro {sizes["micro"]:,}; cross-form duplicates {before - allf.height:,}; '
          f'other-year reports dropped {other}; files without XML {skipped:,}) — {time.time() - t0:.0f} s',
          flush=True)
    return allf

# Діапазони розділів КВЕД-2010 для кожної літери секції (як у NACE Rev. 2).
SECTIONS = [('A', 1, 3), ('B', 5, 9), ('C', 10, 33), ('D', 35, 35), ('E', 36, 39), ('F', 41, 43),
            ('G', 45, 47), ('H', 49, 53), ('I', 55, 56), ('J', 58, 63), ('K', 64, 66), ('L', 68, 68),
            ('M', 69, 75), ('N', 77, 82), ('O', 84, 84), ('P', 85, 85), ('Q', 86, 88), ('R', 90, 93),
            ('S', 94, 96), ('T', 97, 98), ('U', 99, 99)]

def kved_section(col='kved'):
    div = pl.col(col).str.extract(r'^(\d{1,2})', 1).cast(pl.Int32, strict=False)
    expr = pl.lit(None, dtype=pl.Utf8)
    for s, lo, hi in reversed(SECTIONS):
        expr = pl.when(div.is_between(lo, hi)).then(pl.lit(s)).otherwise(expr)
    return expr

FLAG_COLUMNS = ["flag_units_x1000", "flag_balance_mismatch", "flag_extreme_growth", "flag_zero_revenue"]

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




def main() -> pl.DataFrame:
    panel_v1 = pl.read_parquet(OUT / "panel_v1.parquet")
    assert panel_v1["target_year"].max() == 2024

    # 1. Звіти: 2024 = базовий зріз (HF) + пізні подання; 2025 = новий файл.
    base_2024 = pl.read_parquet(hf_hub_download(HF_REPO, "reports/reports_2024.parquet", repo_type="dataset"))
    late_2024 = build_year(2024)
    rep_2024 = latest(pl.concat([base_2024, late_2024], how="diagonal_relaxed"))
    rep_2025 = build_year(2025)
    rep = pl.concat([rep_2024, rep_2025], how="diagonal_relaxed")
    assert rep.select(pl.struct("edrpou", "year").n_unique()).item() == rep.height

    # 2. Значення в цінах 2021 року (клітинка 26).
    VARS = ["revenue", "assets", "equity", "lt_liab", "cur_liab", "net_result"]
    vals = (rep.select(["edrpou", "year", "form", "kved", "obl", "employees"] + VARS)
               .with_columns(pl.lit("own").alias("src")))
    deflator = pl.col("year").replace_strict(DEFL, return_dtype=pl.Float64)
    vals = vals.with_columns([(pl.col(v) / deflator).alias(v) for v in VARS])
    lag = (rep.select(["edrpou", "year", "revenue_prev"])
              .with_columns((pl.col("revenue_prev") /
                             (pl.col("year") - 1).replace_strict(DEFL, default=None, return_dtype=pl.Float64))
                            .alias("revenue_lag"))
              .select(["edrpou", "year", "revenue_lag"]))

    # 3. Ціль і рядки панелі (клітинка 28), лише t = 2024.
    INCOME = ["revenue", "revenue_prev", "net_result", "net_result_prev"]
    no_income = (rep.filter((pl.col("form") == "full") & pl.all_horizontal([pl.col(c).is_null() for c in INCOME]))
                    .select(["edrpou", (pl.col("year") - 1).alias("year")]))
    target = (vals.select(["edrpou", (pl.col("year") - 1).alias("year"),
                           pl.col("revenue").fill_null(0).alias("y_next"), pl.col("form").alias("form_next")])
                  .filter(pl.col("year") == 2024)
                  .join(no_income, on=["edrpou", "year"], how="anti"))
    holdout = (vals.filter(pl.col("year") == 2024)
                   .join(lag, on=["edrpou", "year"], how="left")
                   .join(target, on=["edrpou", "year"], how="inner")
                   .filter(pl.col("revenue") > 0)
                   .rename({"year": "t", "revenue": "y_t"})
                   .with_columns(
                       (pl.col("t") + 1).alias("target_year"),
                       kved_section("kved").alias("kved_section"),
                       pl.col("y_t").log1p().alias("z_t"),
                       pl.when(pl.col("revenue_lag") >= 0).then(pl.col("revenue_lag").log1p()).alias("z_lag"),
                       pl.col("y_next").clip(lower_bound=0).log1p().alias("z_next"),
                   )
                   .with_columns((pl.col("z_next") - pl.col("z_t")).alias("dz_next"))
                   .sort(["edrpou", "t"]))

    # 4. Прапорці аномалій (частина B ноутбука).
    flags = flags_for_panel(add_anomaly_flags(rep))
    holdout = attach_flags(holdout, flags)
    holdout = holdout.select(panel_v1.columns).cast(dict(panel_v1.schema))

    # 5. Звірка з panel_v1: дохід 2024 року в наших звітах має дорівнювати y_next панелі для цілі 2024.
    check = (panel_v1.filter(pl.col("target_year") == 2024).select("edrpou", pl.col("y_next").alias("v1"))
             .join(holdout.select("edrpou", pl.col("y_t").alias("new")), on="edrpou", how="inner"))
    match = float((check["v1"] - check["new"]).abs().le(1e-6 * (1 + check["v1"].abs())).mean())
    print(f"y_2024 matches panel_v1 for {match:.2%} of {check.height:,} shared companies", flush=True)
    assert match > 0.95, "2024 reports differ from the ones used for panel_v1"

    assert (holdout["t"] == 2024).all() and (holdout["target_year"] == 2025).all()
    holdout.write_parquet(OUT / "holdout_2025.parquet")
    print(holdout.select(pl.len().alias("rows"), pl.col("z_lag").is_null().mean().alias("share_lag_missing"),
                         pl.col("dz_next").median().alias("median_dz"),
                         pl.col("has_anomaly").mean().alias("share_anomaly")))
    return holdout


if __name__ == "__main__":
    main()
