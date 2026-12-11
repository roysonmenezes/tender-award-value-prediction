"""Exercise 2 - From Messy Data to Smart Procurement Predictions.

Part 1 (data exploration and validation) is implemented in
``build_quality_report`` and ``run_eda``. The model pipeline
(``train_and_predict``) is completed in Parts 2-3.

Regenerate the Part 1 outputs from the command line:

    python solution.py \
        --tenders /path/tenders_train.csv \
        --awards /path/awards_train.csv \
        --test /path/tenders_test.csv \
        --quality-report quality_report.json \
        --eda-dir eda

All paths are passed in as arguments; no network or database access.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ID_COL = "record_id"
GROUP_COL = "procedure_group_id"
TARGET_COL = "awarded_value"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_raw(path: str) -> pd.DataFrame:
    """Read a supplied CSV with pandas' default missing-token parsing.

    Default parsing is deliberate: the quality report must count missing
    values exactly as ``pd.read_csv(...).isna()`` does.
    """
    return pd.read_csv(path)


def load_features(path: str) -> pd.DataFrame:
    """Read a feature file for modelling: code columns stay strings (keeps leading zeros)."""
    return pd.read_csv(path, dtype={"cpv_code": "string", "nuts_code": "string", ID_COL: "string", GROUP_COL: "string"})


# ---------------------------------------------------------------------------
# Part 1 - data quality and linkage report
# ---------------------------------------------------------------------------
def _missingness(df: pd.DataFrame) -> dict:
    n = len(df)
    counts = df.isna().sum()
    return {
        col: {"count": int(counts[col]), "rate": float(counts[col] / n) if n else 0.0}
        for col in df.columns
    }


def _target_summary(y: pd.Series) -> dict:
    y = pd.to_numeric(y, errors="coerce")
    return {
        "min": float(y.min()),
        "median": float(y.median()),
        "mean": float(y.mean()),
        "p90": float(y.quantile(0.90, interpolation="linear")),
        "p95": float(y.quantile(0.95, interpolation="linear")),
        "p99": float(y.quantile(0.99, interpolation="linear")),
        "max": float(y.max()),
    }


def check_one_to_one_join(tenders: pd.DataFrame, awards: pd.DataFrame) -> pd.DataFrame:
    """Join features and labels, failing loudly unless every record has exactly one label."""
    joined = tenders.merge(awards, on=ID_COL, how="left", validate="one_to_one", indicator=True)
    unmatched = int((joined["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(f"{unmatched} training records have no matching label")
    if joined[TARGET_COL].isna().any():
        raise ValueError("Missing training labels after join")
    return joined.drop(columns="_merge")


def build_quality_report(tenders_path: str, awards_path: str, test_path: str) -> dict:
    """Compute the standardized quality_report.json content on the unmodified data."""
    tenders = load_raw(tenders_path)
    awards = load_raw(awards_path)
    test = load_raw(test_path)

    # Raises if the training join is not strictly one-to-one.
    check_one_to_one_join(tenders, awards)

    train_ids = set(tenders[ID_COL].dropna())
    test_ids = set(test[ID_COL].dropna())
    train_groups = set(tenders[GROUP_COL].dropna())
    test_groups = set(test[GROUP_COL].dropna())

    return {
        "files": {
            "tenders_train": {
                "rows": int(len(tenders)),
                "duplicate_record_id": int(tenders[ID_COL].duplicated().sum()),
                "missingness": _missingness(tenders),
            },
            "awards_train": {
                "rows": int(len(awards)),
                "duplicate_record_id": int(awards[ID_COL].duplicated().sum()),
                "record_id_set_matches_tenders_train": bool(
                    set(awards[ID_COL].dropna()) == train_ids
                ),
            },
            "tenders_test": {
                "rows": int(len(test)),
                "duplicate_record_id": int(test[ID_COL].duplicated().sum()),
                "missingness": _missingness(test),
            },
        },
        "target_train": _target_summary(awards[TARGET_COL]),
        "linkage": {
            "train_test_record_id_overlap": len(train_ids & test_ids),
            "train_test_procedure_group_overlap": len(train_groups & test_groups),
        },
    }


# ---------------------------------------------------------------------------
# Part 1 - exploratory tables and figures (supporting material)
# ---------------------------------------------------------------------------
def _lead_time_days(df: pd.DataFrame) -> pd.Series:
    pub = pd.to_datetime(df["publication_date"], errors="coerce")
    deadline = pd.to_datetime(df["tender_deadline"], errors="coerce")
    return (deadline - pub).dt.days


def run_eda(tenders_path: str, awards_path: str, test_path: str, out_dir: str) -> dict:
    """Write exploratory tables (markdown) and figures (PNG) to ``out_dir``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tenders = load_raw(tenders_path)
    test = load_raw(test_path)
    data = check_one_to_one_join(tenders, load_raw(awards_path))
    y = data[TARGET_COL]
    log_y = np.log1p(y)

    tables: dict[str, pd.DataFrame] = {}

    # Table 1: target distribution, including the tail.
    q = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
    tables["target_distribution"] = pd.DataFrame(
        {
            "statistic": ["count", "min", *[f"p{x * 100:g}" for x in q], "mean", "max", "skew (raw)", "skew (log1p)"],
            "awarded_value_eur": [
                len(y), y.min(), *[y.quantile(x) for x in q], y.mean(), y.max(), y.skew(), log_y.skew()
            ],
        }
    )

    # Table 2: value bands, to show low placeholder-like values and the expensive tail.
    bands = [0, 1, 100, 1_000, 10_000, 100_000, 1e6, 1e7, 1e8, np.inf]
    labels = ["<=1", "(1,100]", "(100,1k]", "(1k,10k]", "(10k,100k]", "(100k,1M]", "(1M,10M]", "(10M,100M]", ">100M"]
    band = pd.cut(y, bins=bands, labels=labels, include_lowest=True)
    tables["value_bands"] = (
        band.value_counts(sort=False).rename("rows").to_frame()
        .assign(share=lambda t: t["rows"] / len(y))
        .rename_axis("awarded_value_band").reset_index()
    )

    # Table 3: missingness train vs test (non-zero only).
    miss = pd.DataFrame({"train_missing": tenders.isna().sum(), "test_missing": test.isna().sum()})
    miss["train_rate"] = miss["train_missing"] / len(tenders)
    miss["test_rate"] = miss["test_missing"] / len(test)
    tables["missingness_nonzero"] = miss[(miss["train_missing"] > 0) | (miss["test_missing"] > 0)].rename_axis("column").reset_index()

    # Table 4: Spearman correlation of numeric features with log1p(target).
    numeric = data.select_dtypes("number").drop(columns=[TARGET_COL, "cpv_code"], errors="ignore")
    numeric = numeric.assign(lead_time_days=_lead_time_days(data))
    tables["spearman_with_log_target"] = (
        numeric.corrwith(log_y, method="spearman").sort_values(ascending=False)
        .rename("spearman_rho").rename_axis("feature").reset_index()
    )

    # Table 5: categorical breakdowns of the target.
    cat_rows = []
    for col in ["procedure_type", "framework_types", "contract_category", "number_of_lots"]:
        g = data.groupby(col, dropna=False)[TARGET_COL]
        for level, s in g:
            cat_rows.append({"feature": col, "level": level, "rows": len(s), "median_eur": s.median(),
                             "share_eq_1_eur": float((s <= 1).mean())})
    tables["target_by_category"] = pd.DataFrame(cat_rows)

    # Table 6: largest awards (sanity check of the expensive tail).
    tables["top10_awards"] = data.nlargest(10, TARGET_COL)[
        [TARGET_COL, "cpv_code", "number_of_lots", "minimum_annual_turnover_eur",
         "minimum_employees", "planned_contract_duration_days", "framework_types"]
    ]

    # Table 7: lead-time anomalies and train/test period.
    lead = _lead_time_days(data)
    tables["dates_and_lead_time"] = pd.DataFrame(
        {
            "check": ["train publication range", "test publication range", "lead time missing",
                      "lead time < 0 days", "lead time median days", "lead time min / max days"],
            "value": [
                f"{tenders['publication_date'].min()} .. {tenders['publication_date'].max()}",
                f"{test['publication_date'].min()} .. {test['publication_date'].max()}",
                int(lead.isna().sum()), int((lead < 0).sum()), float(lead.median()),
                f"{lead.min():.0f} / {lead.max():.0f}",
            ],
        }
    )

    md = ["# Exercise 2 - Part 1 exploratory tables", ""]
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
        md += [f"## {name}", "", t.to_markdown(index=False, floatfmt=",.4g") if _has_tabulate() else t.to_string(index=False), ""]
    (out / "eda_tables.md").write_text("\n".join(md), encoding="utf-8")

    # Figure 1: raw vs log1p target distribution.
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(y / 1e6, bins=100, color="#4C72B0")
    ax[0].set(title="Awarded value (raw)", xlabel="EUR million", ylabel="rows", yscale="log")
    ax[1].hist(log_y, bins=80, color="#4C72B0")
    for v, lab in [(np.log1p(1), "EUR 1"), (np.log1p(y.median()), "median")]:
        ax[1].axvline(v, color="#C44E52", ls="--", lw=1)
        ax[1].text(v, ax[1].get_ylim()[1] * 0.9, f" {lab}", color="#C44E52", fontsize=8)
    ax[1].set(title="log(1 + awarded value)", xlabel="log1p(EUR)", ylabel="rows")
    fig.tight_layout()
    fig.savefig(out / "fig1_target_distribution.png", dpi=150)
    plt.close(fig)

    # Figure 2: strongest numeric driver vs target (log-log).
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(np.log1p(data["minimum_annual_turnover_eur"]), log_y, s=3, alpha=0.3, color="#4C72B0")
    ax[0].set(title="Min. annual turnover vs award (log scales)", xlabel="log1p(min. turnover EUR)", ylabel="log1p(award EUR)")
    ax[1].scatter(data["planned_contract_duration_days"], log_y, s=3, alpha=0.3, color="#55A868")
    ax[1].set(title="Planned duration vs award", xlabel="planned duration (days)", ylabel="log1p(award EUR)")
    fig.tight_layout()
    fig.savefig(out / "fig2_drivers.png", dpi=150)
    plt.close(fig)

    # Figure 3: target by number of lots.
    fig, ax = plt.subplots(figsize=(7, 4))
    lots = sorted(data["number_of_lots"].unique())
    ax.boxplot([log_y[data["number_of_lots"] == k] for k in lots], tick_labels=[str(k) for k in lots], showfliers=False)
    ax.set(title="log1p(award) by number of lots", xlabel="number_of_lots", ylabel="log1p(award EUR)")
    fig.tight_layout()
    fig.savefig(out / "fig3_lots.png", dpi=150)
    plt.close(fig)

    return tables


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
    except ImportError:
        return False
    return True


# ---------------------------------------------------------------------------
# Part 2 - join, clean and engineer features
# ---------------------------------------------------------------------------
# Raw columns never used as predictors:
#   record_id, procedure_group_id  identifiers (assignment rule)
#   buyer_country                  constant (DEU in every row)
#   buyer_name                     ~1,400 unnormalised names; replaced by derived buyer_type/buyer_freq
#   two_seater_company_cars,       no plausible relation to contract scope and no signal in
#   company_headquarters_region    the training data (Spearman ~0, flat regional medians)
#   publication_date, tender_deadline, cpv_code, nuts_code
#                                  replaced by the derived features below

ISO_COLS = [
    "requires_iso_9001", "requires_iso_14001", "requires_iso_45001",
    "requires_iso_50001", "requires_iso_27001",
]

# Ordered (first match wins) keyword rules on the lower-cased buyer name.
BUYER_TYPE_RULES = [
    ("federal", ("bundes", "bund ", "autobahn", "wasserstraßen", "wasserstrassen", "bima")),
    ("health", ("klinik", "krankenhaus", "universitätsmedizin", "spital")),
    ("education", ("universit", "hochschule", "studierendenwerk", "studentenwerk", "schule")),
    ("public_company", ("gmbh", " ag", "aör", "eigenbetrieb", "stadtwerke", "wohnungs", "zweckverband", "e.v.")),
    ("state", ("landesbetrieb", "landesamt", "land ", "freistaat", "staatlich", "ministerium", "staatsbetrieb", "landes")),
    ("district", ("landkreis", "kreis")),
    ("city", ("stadt", "städt", "magistrat", "bürgermeister")),
    ("municipality", ("gemeinde", "amt ", "markt ", "samtgemeinde", "verbandsgemeinde")),
]

# Feature lists produced by FeatureEngineer.
NUMERIC_FEATURES = [
    "number_of_lots", "minimum_company_age_years", *ISO_COLS,
    "log_min_turnover", "log_min_employees", "log_duration_days",
    "iso_count", "log_turnover_per_employee", "log_turnover_per_day",
    "log_turnover_per_lot", "at_turnover_floor",
    "lead_time_days", "lead_time_negative", "deadline_missing",
    "pub_month", "cpv_specificity", "nuts_missing", "is_framework",
    "log_buyer_freq",
]
CATEGORICAL_FEATURES = [
    "procurement_method", "procedure_type", "contract_category",
    "framework_types", "cpv_group", "nuts_region", "buyer_type",
]


def _buyer_type(name) -> str:
    if not isinstance(name, str):
        return "missing"
    n = f" {name.lower()} "
    for label, keys in BUYER_TYPE_RULES:
        if any(k in n for k in keys):
            return label
    return "other"


def _cpv_specificity(code) -> float:
    """Number of significant CPV digits (8-digit code without trailing zeros).

    E.g. 45000000 -> 2 (division only), 45233120 -> 7 (very specific).
    """
    if not isinstance(code, str) or not code:
        return np.nan
    first = code.split("|")[0]
    return float(len(first.rstrip("0")))


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Clean raw tender columns and derive predictors.

    Row-wise features need nothing from other rows. Two features are
    data-driven and are learned in ``fit`` from the fitting rows only:
      * ``at_turnover_floor``: turnover <= the smallest turnover seen in fit data
        (the floor where placeholder EUR 1 awards concentrate, see Part 1);
      * ``log_buyer_freq``: how many fitting rows a buyer has (unseen buyers -> 0).
    ``transform`` never updates these learned values.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.turnover_floor_ = float(pd.to_numeric(X["minimum_annual_turnover_eur"]).min())
        self.buyer_counts_ = X["buyer_name"].fillna("missing").value_counts().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        out = pd.DataFrame(index=X.index)

        num = lambda c: pd.to_numeric(X[c], errors="coerce").astype(float)  # noqa: E731
        turnover = num("minimum_annual_turnover_eur")
        employees = num("minimum_employees")
        duration = num("planned_contract_duration_days")
        lots = num("number_of_lots")

        # Supplied numeric fields (skewed money/size fields on log scale).
        out["number_of_lots"] = lots
        out["minimum_company_age_years"] = num("minimum_company_age_years")
        for c in ISO_COLS:
            out[c] = num(c)
        out["log_min_turnover"] = np.log1p(turnover.clip(lower=0))
        out["log_min_employees"] = np.log1p(employees.clip(lower=0))
        out["log_duration_days"] = np.log1p(duration.clip(lower=0))

        # Derived predictors.
        out["iso_count"] = X[ISO_COLS].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        out["log_turnover_per_employee"] = np.log1p(turnover / employees.clip(lower=1))
        out["log_turnover_per_day"] = np.log1p(turnover / duration.clip(lower=1))
        out["log_turnover_per_lot"] = np.log1p(turnover / lots.clip(lower=1))
        out["at_turnover_floor"] = (turnover <= self.turnover_floor_).astype(float)

        pub = pd.to_datetime(X["publication_date"], errors="coerce")
        deadline = pd.to_datetime(X["tender_deadline"], errors="coerce")
        lead = (deadline - pub).dt.days.astype(float)
        out["lead_time_days"] = lead  # negative values kept and flagged, not clipped
        out["lead_time_negative"] = (lead < 0).astype(float)
        out["deadline_missing"] = lead.isna().astype(float)
        out["pub_month"] = pub.dt.month.astype(float)

        cpv = X["cpv_code"].astype("string")
        out["cpv_specificity"] = cpv.map(_cpv_specificity).astype(float)
        nuts = X["nuts_code"].astype("string")
        out["nuts_missing"] = nuts.isna().astype(float)
        framework = X["framework_types"].astype("string").fillna("missing")
        out["is_framework"] = framework.str.contains("fa-", regex=False).astype(float)
        out["log_buyer_freq"] = np.log1p(
            X["buyer_name"].fillna("missing").map(self.buyer_counts_).fillna(0).astype(float)
        )

        # Categorical features; missing becomes its own explicit level.
        def cat(s: pd.Series) -> pd.Series:
            return s.astype("string").fillna("missing").astype(object)

        out["procurement_method"] = cat(X["procurement_method"])
        out["procedure_type"] = cat(X["procedure_type"])
        out["contract_category"] = cat(X["contract_category"])
        out["framework_types"] = framework.astype(object)
        out["cpv_group"] = cat(cpv.str.split("|").str[0].str[:3])  # e.g. 452 = civil engineering works
        out["nuts_region"] = cat(nuts.str.split("|").str[0].str[:3])  # NUTS-1 = federal state
        out["buyer_type"] = X["buyer_name"].map(_buyer_type).astype(object)
        return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor(scale: bool = True):
    """Full preprocessing pipeline; every learned step is fitted on fitting data only.

    FeatureEngineer -> ColumnTransformer:
      numeric: median imputation (+ missing indicators) -> optional standard scaling
      categorical: one-hot encoding, rare levels (< 20 fit rows) pooled, unseen levels ignored
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    columns = ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("features", FeatureEngineer()), ("columns", columns)])


def load_training_data(tenders_path: str, awards_path: str):
    """Join training features and labels one-to-one; return (X, y, groups).

    X keeps the raw feature columns (identifiers removed); groups holds
    procedure_group_id for grouped validation only.
    """
    data = check_one_to_one_join(load_features(tenders_path), load_raw(awards_path))
    y = pd.to_numeric(data[TARGET_COL], errors="raise").astype(float)
    groups = data[GROUP_COL].copy()
    X = data.drop(columns=[ID_COL, GROUP_COL, TARGET_COL])
    return X, y, groups


# ---------------------------------------------------------------------------
# Part 3 - train and evaluate regression models
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
VALIDATION_STRATEGY = "chronological_grouped"
VALIDATION_FRACTION = 0.20  # latest 20% of procedures form the validation partition


def rmsle(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))


def chronological_grouped_split(X: pd.DataFrame, groups: pd.Series, fraction: float = VALIDATION_FRACTION):
    """Boolean masks (fit, validation) with whole procedures on one side only.

    Procedures are ordered by their earliest tender publication date (ties broken
    by group id for determinism); the latest ``fraction`` of procedures become
    validation, so the model is always validated on later tenders than it saw.
    """
    first_pub = pd.to_datetime(X["publication_date"], errors="coerce").groupby(groups).min()
    order = first_pub.reset_index().sort_values(["publication_date", groups.name], kind="mergesort")
    n_val = int(round(len(order) * fraction))
    val_groups = set(order[groups.name].iloc[len(order) - n_val:])
    val = groups.isin(val_groups).to_numpy()
    return ~val, val


class MedianBaseline:
    """Predicts the median awarded_value of the fitting partition for every row."""

    def fit(self, X, y):
        self.median_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.median_)


class LogTargetModel:
    """Preprocessing + regressor trained on log1p(awarded_value).

    Minimising squared error on log1p is exactly the RMSLE objective. Predictions
    are mapped back with expm1 and clipped to be non-negative.
    """

    def __init__(self, regressor, scale: bool):
        self.regressor = regressor
        self.scale = scale

    def fit(self, X, y):
        from sklearn.base import clone
        from sklearn.pipeline import Pipeline

        self.pipeline_ = Pipeline(
            [("preprocess", build_preprocessor(scale=self.scale)), ("model", clone(self.regressor))]
        )
        self.pipeline_.fit(X, np.log1p(np.asarray(y, dtype=float)))
        return self

    def predict(self, X):
        return np.clip(np.expm1(self.pipeline_.predict(X)), 0, None)


def make_models() -> dict:
    """Candidate models with fixed, documented hyperparameters and seeds."""
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    return {
        "median_baseline": MedianBaseline(),
        "ridge": LogTargetModel(Ridge(alpha=1.0), scale=True),
        "random_forest": LogTargetModel(
            RandomForestRegressor(
                n_estimators=300, min_samples_leaf=2, max_features=0.5,
                n_jobs=-1, random_state=RANDOM_STATE,
            ),
            scale=False,
        ),
        "extra_trees": LogTargetModel(
            ExtraTreesRegressor(
                n_estimators=300, min_samples_leaf=2, max_features=0.5,
                n_jobs=-1, random_state=RANDOM_STATE,
            ),
            scale=False,
        ),
        "hist_gradient_boosting": LogTargetModel(
            HistGradientBoostingRegressor(
                max_iter=600, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
                l2_regularization=1.0, random_state=RANDOM_STATE,
            ),
            scale=False,
        ),
    }


def evaluate_models(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> dict:
    """Fit every candidate on the fitting partition and score it on the identical
    validation rows. Returns the validation_metrics.json content; the supervised
    model with the lowest validation RMSLE is selected."""
    fit, val = chronological_grouped_split(X, groups)
    overlap_rows = int(groups[val].isin(set(groups[fit])).sum())
    if overlap_rows:
        raise RuntimeError("procedure groups overlap between fit and validation")

    scores = {}
    for name, model in make_models().items():
        model.fit(X[fit], y[fit])
        pred = model.predict(X[val])
        scores[name] = {"rmsle": rmsle(y[val], pred), "mae": mae(y[val], pred)}

    supervised = {k: v for k, v in scores.items() if k != "median_baseline"}
    selected = min(supervised, key=lambda k: supervised[k]["rmsle"])
    return {
        "validation": {
            "strategy": VALIDATION_STRATEGY,
            "fit_rows": int(fit.sum()),
            "validation_rows": int(val.sum()),
            "procedure_group_overlap_rows": overlap_rows,
        },
        "models": scores,
        "selected_model": selected,
    }


def _fit_and_predict(tenders_path: str, awards_path: str, test_path: str):
    """Validate, select, refit the selected model on all training rows, predict test."""
    X, y, groups = load_training_data(tenders_path, awards_path)
    metrics = evaluate_models(X, y, groups)

    test = load_features(test_path)
    model = make_models()[metrics["selected_model"]]
    model.fit(X, y)  # all labeled training rows are eligible for the final refit
    pred = model.predict(test.drop(columns=[ID_COL, GROUP_COL]))

    # EUR amounts are reported in cents (2 decimal places).
    predictions = pd.DataFrame(
        {"record_id": test[ID_COL].astype(str), "predicted_value": np.round(pred.astype(float), 2)}
    )
    if not np.isfinite(predictions["predicted_value"]).all() or (predictions["predicted_value"] < 0).any():
        raise RuntimeError("invalid predictions")
    if predictions["record_id"].duplicated().any() or len(predictions) != len(test):
        raise RuntimeError("prediction IDs do not match the test file")
    return predictions, metrics


def train_and_predict(
    tenders_path: str, awards_path: str, test_path: str
) -> pd.DataFrame:
    """Train on the supplied labeled files and return predictions for test_path.

    Returns columns, in order: record_id,predicted_value - one row per test ID,
    finite non-negative EUR values. Only the supplied paths are read.
    """
    predictions, _ = _fit_and_predict(tenders_path, awards_path, test_path)
    return predictions


# ---------------------------------------------------------------------------
# Command line entry point
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tenders", required=True)
    p.add_argument("--awards", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--quality-report", help="write quality_report.json to this path")
    p.add_argument("--eda-dir", help="write exploratory tables/figures to this directory")
    p.add_argument("--validation-metrics", help="write validation_metrics.json to this path")
    p.add_argument("--predictions", help="write predictions.csv to this path")
    a = p.parse_args()

    if a.validation_metrics or a.predictions:
        predictions, metrics = _fit_and_predict(a.tenders, a.awards, a.test)
        if a.validation_metrics:
            Path(a.validation_metrics).write_text(
                json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            print(f"wrote {a.validation_metrics} (selected: {metrics['selected_model']})")
        if a.predictions:
            predictions.to_csv(a.predictions, index=False, float_format="%.2f")
            print(f"wrote {a.predictions}")

    if a.quality_report:
        report = build_quality_report(a.tenders, a.awards, a.test)
        Path(a.quality_report).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"wrote {a.quality_report}")
    if a.eda_dir:
        run_eda(a.tenders, a.awards, a.test, a.eda_dir)
        print(f"wrote exploratory outputs to {a.eda_dir}")


if __name__ == "__main__":
    main()
