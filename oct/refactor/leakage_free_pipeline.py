"""Leakage-free next-visit prediction for the Larestan growth cohort.

Strategy 1 classifies the nutritional category at the next scheduled age.
Strategy 2 predicts the change in Z-score over that same interval and, separately,
classifies a velocity-matched shift. The two tasks are never scored with each
other's metrics.

Predictors are an explicit allow-list of column names. A column enters a window
only when its registered age is at or before the visit being predicted. Substring
matching is not used. Preprocessing is fit inside each training fold. Splits are
made on the national identifier before any fold-level statistic is calculated.

Running this file does not modify the source CSV and does not execute
version2_invalidated.py.
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier

RANDOM_STATE = 42
BOOTSTRAP_DRAWS = 1000
REFERENCE_SHIFT = 0.67
REFERENCE_MONTHS = 6.0
EXTREME_Z = 8.0
AIC_CANDIDATE_CAP = 12
AIC_MAX_FEATURES = 5

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data-oct.csv"
DEFAULT_OUTPUT = ROOT / "results" / "leakage_free"

# Time-invariant covariates named for the baseline scenario. Pregnancy-loss and
# delivery type are omitted: the first was withdrawn, and the 1/2 delivery codes
# were not verified. Code 3 on the maternal history items is missing, not "no".
BASELINE = (
    "sex_boy",
    "gestational_weeks",
    "birth_order",
    "maternal_age_pregnancy",
    "maternal_underweight",
    "gestational_hypertension",
    "gestational_diabetes",
)

# Exact column to age in months. Ages are not inferred from the text of the name.
COLUMN_AGE = {
    "height_birth_cm": 0,
    "weight_birth_g": 0,
    "headcirc_birth_cm": 0,
    "ht_birth_zscore": 0,
    "wt_birth_zscore": 0,
    "BMI_birth_zscore": 0,
    "headcirc_15d_cm": 0.5,
    "height_6m_cm": 6,
    "weight_6m_g": 6,
    "ht_6m_zscore": 6,
    "wt_6m_zscore": 6,
    "BMI_6m_zscore": 6,
    "height_12m_cm": 12,
    "weight_12m_g": 12,
    "headcirc_1y_cm": 12,
    "ht_1y_zscore": 12,
    "wt_12m_zscore": 12,
    "BMI_12m_zscore": 12,
    "height_18m_cm": 18,
    "weight_18m_g": 18,
    "ht_18m_zscore": 18,
    "wt_18m_zscore": 18,
    "BMI_18m_zscore": 18,
    "height_24m_cm": 24,
    "weight_24m_g": 24,
    "ht_24m_zscore": 24,
    "wt_24m_zscore": 24,
    "BMI_24m_zscore": 24,
    "height_36m_cm": 36,
    "weight_36m_g": 36,
    "ht_36m_zscore": 36,
    "wt_3y_zscore": 36,
    "BMI_36m_zscore": 36,
    "height_48m_cm": 48,
    "weight_48m_g": 48,
    "ht_48m_zscore": 48,
    "wt_4y_zscore": 48,
    "BMI_4y_zscore": 48,
}

Z_COLUMN = {
    "HAZ": {
        0: "ht_birth_zscore",
        6: "ht_6m_zscore",
        12: "ht_1y_zscore",
        18: "ht_18m_zscore",
        24: "ht_24m_zscore",
        36: "ht_36m_zscore",
        48: "ht_48m_zscore",
    },
    "WAZ": {
        0: "wt_birth_zscore",
        6: "wt_6m_zscore",
        12: "wt_12m_zscore",
        18: "wt_18m_zscore",
        24: "wt_24m_zscore",
        36: "wt_3y_zscore",
        48: "wt_4y_zscore",
    },
    "BAZ": {
        0: "BMI_birth_zscore",
        6: "BMI_6m_zscore",
        12: "BMI_12m_zscore",
        18: "BMI_18m_zscore",
        24: "BMI_24m_zscore",
        36: "BMI_36m_zscore",
        48: "BMI_4y_zscore",
    },
}

SEVERE = {
    "HAZ": "Severe_short_stature",
    "WAZ": "Severe_underweight",
    "BAZ": "Severe_low_BMI_for_age",
}
MODERATE = {
    "HAZ": "Short_stature",
    "WAZ": "Underweight",
    "BAZ": "Moderate_low_BMI_for_age",
}
NOT_LOW = "Not_low"

WINDOWS = (
    {"name": "birth_to_6m", "t": 0, "t_next": 6},
    {"name": "m6_to_12m", "t": 6, "t_next": 12},
    {"name": "m12_to_18m", "t": 12, "t_next": 18},
    {"name": "m18_to_24m", "t": 18, "t_next": 24},
    {"name": "m24_to_36m", "t": 24, "t_next": 36},
    {"name": "m36_to_48m", "t": 36, "t_next": 48},
)

SCENARIOS = (
    "S1_All_Data",
    "S2_No_Zscores",
    "S3_No_Base_Data",
    "S4_Zscore_Only",
    "S5_Base_Only",
    "S6_Raw_Only",
    "S7_Anthropometry",
)

CLASSIFIERS = (
    "Majority_baseline",
    "Persistence_baseline",
    "Multinomial_Logistic",
    "Random_Forest",
    "Support_Vector_Classifier",
    "Neural_Network_MLP",
    "KNN",
    "XGBoost",
)
REGRESSORS = (
    "Zero_change_baseline",
    "Mean_baseline",
    "Linear_Regression",
    "Random_Forest_Regression",
    "Gradient_Boosting_Regression",
    "SVR",
    "MLP_Regression",
    "KNN_Regression",
)
BINARY_CLASSIFIERS = (
    "Majority_baseline",
    "Logistic_Regression",
    "Random_Forest",
    "Support_Vector_Classifier",
    "XGBoost",
)
SCALE_MODELS = {
    "Multinomial_Logistic",
    "Support_Vector_Classifier",
    "Neural_Network_MLP",
    "KNN",
    "Linear_Regression",
    "SVR",
    "MLP_Regression",
    "KNN_Regression",
    "Logistic_Regression",
    "OLS_AIC",
    "OLS_BIC",
    "MNLogit_AIC",
    "MNLogit_BIC",
}
OVERSAMPLE_MODELS = {"Neural_Network_MLP", "KNN"}
STEPWISE_SCENARIOS = {"S1_All_Data", "S5_Base_Only"}

PLAUSIBLE = {
    "weight_birth_g": (400, 6000),
    "height_birth_cm": (25, 65),
    "headcirc_birth_cm": (25, 60),
    "headcirc_15d_cm": (25, 60),
    "headcirc_1y_cm": (30, 60),
    "maternal_age_pregnancy": (12, 55),
    "gestational_weeks": (20, 45),
    "birth_order": (1, 20),
}
for _age in (6, 12, 18, 24, 36, 48):
    PLAUSIBLE[f"weight_{_age}m_g"] = (1000, 35000)
    PLAUSIBLE[f"height_{_age}m_cm"] = (45, 140)


def interval_months(window):
    delta_t = window["t_next"] - window["t"]
    if delta_t not in (6, 12):
        raise AssertionError(f"Unexpected interval length: {delta_t}")
    return delta_t


def shift_threshold(delta_t):
    """Absolute Z change that matches a 0.67 shift over 6 months.

    A 0.67 change in 6 months is twice the monthly velocity of a 0.67 change in
    12 months. The classification flag uses 0.67 on 6-month windows and 1.34 on
    12-month windows so both flags mean the same monthly velocity. This is a
    study rule, not a clinical standard.
    """
    return REFERENCE_SHIFT * (delta_t / REFERENCE_MONTHS)


def _columns_at_or_before(t_months, kind):
    selected = []
    for column, age in COLUMN_AGE.items():
        if age > t_months:
            continue
        is_z = "_zscore" in column
        is_head = column.startswith("headcirc_")
        is_body = column.startswith("height_") or column.startswith("weight_")
        if kind == "z" and is_z:
            selected.append(column)
        elif kind == "body" and is_body:
            selected.append(column)
        elif kind == "head" and is_head:
            selected.append(column)
    return tuple(selected)


def allowlist(scenario, t_months):
    """Return the exact predictor names permitted at a visit of age t_months."""
    baseline = tuple(BASELINE) + tuple(f"{name}_missing" for name in BASELINE)
    body = _columns_at_or_before(t_months, "body")
    zscores = _columns_at_or_before(t_months, "z")
    head = _columns_at_or_before(t_months, "head")
    if scenario == "S1_All_Data":
        columns = baseline + body + zscores
    elif scenario == "S2_No_Zscores":
        columns = baseline + body
    elif scenario == "S3_No_Base_Data":
        columns = body + zscores
    elif scenario == "S4_Zscore_Only":
        columns = zscores
    elif scenario == "S5_Base_Only":
        columns = baseline
    elif scenario == "S6_Raw_Only":
        columns = body
    elif scenario == "S7_Anthropometry":
        columns = body + head
    else:
        raise KeyError(scenario)
    if len(columns) != len(set(columns)):
        raise AssertionError(f"Duplicate predictor in {scenario} at {t_months}")
    return columns


def assert_predictors(columns, t_months, target_columns):
    """Stop before training if any predictor is from a later visit or is the target."""
    if set(columns) & set(target_columns):
        raise AssertionError(
            f"Target column leaked into predictors at month {t_months}: "
            f"{set(columns) & set(target_columns)}"
        )
    for column in columns:
        if column in COLUMN_AGE:
            if COLUMN_AGE[column] > t_months:
                raise AssertionError(
                    f"{column} is from month {COLUMN_AGE[column]} and cannot "
                    f"predict a visit at month {t_months}"
                )
        elif column in BASELINE or column.endswith("_missing"):
            pass
        else:
            raise AssertionError(f"Unregistered predictor: {column}")
        lowered = column.lower()
        if "imputation" in lowered or "deltaz" in lowered or "delta" in lowered:
            raise AssertionError(f"Derived or imputed column was selected: {column}")
    for required in BASELINE:
        if required not in allowlist("S5_Base_Only", t_months):
            raise AssertionError(f"Baseline scenario lost {required}")
        if required not in allowlist("S1_All_Data", t_months):
            raise AssertionError(f"Combined scenario lost {required}")


def future_z_columns(t_months):
    """Return every stored Z-score column registered after visit t."""
    return tuple(
        column
        for indicator in Z_COLUMN
        for age, column in Z_COLUMN[indicator].items()
        if age > t_months
    )


def assert_no_future_predictors(columns, t_months, target_columns):
    """Hard runtime guard: no target, future Z-score, or later visit enters X."""
    selected = set(columns)
    target_set = set(target_columns)
    future_z = set(future_z_columns(t_months))
    leaked_target = selected & target_set
    leaked_future_z = selected & future_z
    leaked_age = {
        column for column in selected
        if column in COLUMN_AGE and COLUMN_AGE[column] > t_months
    }
    if leaked_target or leaked_future_z or leaked_age:
        raise AssertionError(
            "Future/target leakage guard failed: "
            f"target={sorted(leaked_target)}, future_z={sorted(leaked_future_z)}, "
            f"later_age={sorted(leaked_age)}"
        )
    assert_predictors(columns, t_months, target_columns)


def test_allowlists():
    """Lock the column registry against the substring bug and the renamed Z columns."""
    legacy_tokens = ("birth", "6m")
    legacy_hits = [
        column
        for column in COLUMN_AGE
        if any(token in column.lower() for token in legacy_tokens)
        and COLUMN_AGE[column] > 6
    ]
    if "height_36m_cm" not in legacy_hits or "ht_36m_zscore" not in legacy_hits:
        raise AssertionError("The legacy substring test no longer demonstrates the bug")
    if "BMI_36m_zscore" not in legacy_hits:
        raise AssertionError("BMI at 36 months should be a legacy substring hit")

    early = allowlist("S1_All_Data", 6)
    for banned in ("height_36m_cm", "weight_36m_g", "ht_36m_zscore", "BMI_36m_zscore", "wt_3y_zscore"):
        if banned in early:
            raise AssertionError(f"{banned} entered the 6-month predictor list")
    if "wt_3y_zscore" not in allowlist("S1_All_Data", 36):
        raise AssertionError("36-month weight Z-score is missing from its own window")
    if "wt_4y_zscore" in allowlist("S1_All_Data", 36):
        raise AssertionError("48-month weight Z-score entered the 36-month window")
    if "BMI_4y_zscore" not in allowlist("S4_Zscore_Only", 48):
        raise AssertionError("48-month BMI-for-age Z-score is missing from its window")
    if allowlist("S4_Zscore_Only", 24) != _columns_at_or_before(24, "z"):
        raise AssertionError("WHO growth-index list and S4 diverged")
    for name in BASELINE:
        if name not in allowlist("S5_Base_Only", 0):
            raise AssertionError(f"S5 does not retain {name}")
    if "sex_boy" in allowlist("S4_Zscore_Only", 24):
        raise AssertionError("Z-score scenario contains a baseline field")
    if "headcirc_15d_cm" in allowlist("S7_Anthropometry", 0):
        raise AssertionError("Day-15 head circumference was treated as known at birth")
    if "headcirc_15d_cm" not in allowlist("S7_Anthropometry", 6):
        raise AssertionError("Day-15 head circumference is missing after birth")
    if "headcirc_1y_cm" in allowlist("S7_Anthropometry", 6):
        raise AssertionError("12-month head circumference entered the 6-month window")
    for t_months in (0, 6, 12, 18, 24, 36, 48):
        for scenario in SCENARIOS:
            columns = allowlist(scenario, t_months)
            assert_no_future_predictors(columns, t_months, [])
            for column in columns:
                if column in COLUMN_AGE and COLUMN_AGE[column] > t_months:
                    raise AssertionError(
                        f"Future column {column} entered {scenario} at t={t_months}"
                    )
    if Z_COLUMN["HAZ"][12] != "ht_1y_zscore":
        raise AssertionError("12-month height Z-score must be ht_1y_zscore")
    if Z_COLUMN["WAZ"][36] != "wt_3y_zscore" or Z_COLUMN["WAZ"][48] != "wt_4y_zscore":
        raise AssertionError("Weight Z-score column names do not match the stored file")
    if Z_COLUMN["BAZ"][48] != "BMI_4y_zscore":
        raise AssertionError("48-month BMI-for-age Z-score must be BMI_4y_zscore")
    for window in WINDOWS:
        targets = [Z_COLUMN[indicator][window["t_next"]] for indicator in Z_COLUMN]
        for scenario in SCENARIOS:
            columns = allowlist(scenario, window["t"])
            assert_predictors(columns, window["t"], targets)
    if abs(shift_threshold(6) - 0.67) > 1e-12:
        raise AssertionError("6-month threshold drifted from 0.67")
    if abs(shift_threshold(12) - 1.34) > 1e-12:
        raise AssertionError("12-month threshold is not twice 0.67")
    if abs(shift_threshold(6) / 6 - shift_threshold(12) / 12) > 1e-12:
        raise AssertionError("Velocity is not equal across interval lengths")


def test_group_split():
    groups = np.array([1, 1, 2, 2, 3, 3, 4, 4])
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=RANDOM_STATE)
    for train, test in splitter.split(np.zeros((8, 1)), labels, groups):
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("A child identifier appeared on both sides of a split")


class FoldPreprocessor:
    """Impute, drop training-fold constants, and optionally scale from training rows only."""

    def fit(self, frame):
        cleaned = frame.replace([np.inf, -np.inf], np.nan)
        self.median_ = cleaned.median(numeric_only=True)
        imputed = cleaned.fillna(self.median_)
        self.keep_ = [column for column in imputed.columns if imputed[column].nunique(dropna=True) > 1]
        kept = imputed[self.keep_]
        self.mean_ = kept.mean(numeric_only=True)
        scale = kept.std(ddof=0, numeric_only=True).replace(0, 1.0)
        self.scale_ = scale.fillna(1.0)
        return self

    def transform(self, frame, scale):
        cleaned = frame.replace([np.inf, -np.inf], np.nan)
        imputed = cleaned.fillna(self.median_)
        if not self.keep_:
            return imputed.iloc[:, 0:0].copy()
        transformed = imputed[self.keep_].copy()
        if scale:
            transformed = (transformed - self.mean_) / self.scale_
        return transformed


def test_preprocessor_ignores_test_rows():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 100.0]})
    test = pd.DataFrame({"a": [1000.0, np.nan]})
    processor = FoldPreprocessor().fit(train)
    transformed = processor.transform(test, scale=False)
    if transformed.iloc[1, 0] != 2.5:
        raise AssertionError("Imputation did not use the training-fold median")
    if transformed.iloc[0, 0] != 1000.0:
        raise AssertionError("Observed test value was overwritten")
    scaled = processor.transform(test, scale=True)
    train_mean = float(train["a"].mean())
    train_scale = float(train["a"].std(ddof=0))
    expected = (1000.0 - train_mean) / train_scale
    if abs(scaled.iloc[0, 0] - expected) > 1e-9:
        raise AssertionError("Scaler used a statistic other than the training fold")


def _blank_log():
    return []


def _set_bounds(series, low, high, column, log):
    numeric = pd.to_numeric(series, errors="coerce")
    outside = numeric.notna() & ((numeric < low) | (numeric > high))
    log.append({"item": column, "rule": f"outside {low} to {high}", "n": int(outside.sum())})
    return numeric.mask(outside)


def _yes_no(series, column, log):
    numeric = pd.to_numeric(series, errors="coerce")
    codes = numeric.value_counts(dropna=False).to_dict()
    log.append({"item": column, "rule": f"codes {codes}; 1=yes, 2=no, other=missing", "n": int((~numeric.isin([1, 2])).sum())})
    return pd.Series(np.where(numeric.eq(1), 1.0, np.where(numeric.eq(2), 0.0, np.nan)), index=series.index)


def load_and_clean(path):
    frame = pd.read_csv(path, dtype={"national_id": str})
    frame.columns = [str(column).strip() for column in frame.columns]
    if not frame["national_id"].is_unique:
        raise AssertionError("national_id is not unique; child-level splits would be ambiguous")
    log = _blank_log()
    cleaned = pd.DataFrame({"national_id": frame["national_id"].astype(str)})
    sex = pd.to_numeric(frame["gender"], errors="coerce")
    cleaned["sex_boy"] = pd.Series(np.where(sex.eq(2), 1.0, np.where(sex.eq(1), 0.0, np.nan)), index=frame.index)
    log.append({"item": "gender", "rule": "1=girl, 2=boy; other set to missing", "n": int(cleaned["sex_boy"].isna().sum())})
    cleaned["gestational_weeks"] = _set_bounds(frame["gestational_weeks"], 20, 45, "gestational_weeks", log)
    cleaned["birth_order"] = _set_bounds(frame["birth_order"], 1, 20, "birth_order", log)
    cleaned["maternal_age_pregnancy"] = _set_bounds(
        frame["mother_age_pregnancy"], 12, 55, "maternal_age_pregnancy", log
    )
    cleaned["maternal_underweight"] = _yes_no(frame["mother_underweight"], "maternal_underweight", log)
    cleaned["gestational_hypertension"] = _yes_no(frame["mother_hypertension"], "gestational_hypertension", log)
    cleaned["gestational_diabetes"] = _yes_no(frame["gestational_diabetes"], "gestational_diabetes", log)
    for column, (low, high) in PLAUSIBLE.items():
        if column in cleaned.columns or column not in frame.columns:
            continue
        cleaned[column] = _set_bounds(frame[column], low, high, column, log)
    for column in COLUMN_AGE:
        if column in cleaned.columns:
            continue
        if column not in frame.columns:
            raise AssertionError(f"Required source column is absent: {column}")
        if column.endswith("_zscore"):
            numeric = pd.to_numeric(frame[column], errors="coerce")
            extreme = numeric.notna() & (numeric.abs() > EXTREME_Z)
            log.append({"item": column, "rule": f"absolute value above {EXTREME_Z}", "n": int(extreme.sum())})
            cleaned[column] = numeric.mask(extreme)
        else:
            raise AssertionError(f"No plausible-range rule for {column}")
    for name in BASELINE:
        cleaned[f"{name}_missing"] = cleaned[name].isna().astype(float)
    if "abortion_history" in allowlist("S1_All_Data", 48) or "delivery_type" in allowlist("S1_All_Data", 48):
        raise AssertionError("A withdrawn or unverified field entered the allow-list")
    banned = [
        column
        for column in frame.columns
        if "Imputation" in column or "DeltaZ" in column or str(column).startswith("Unnamed")
    ]
    for window in WINDOWS:
        for scenario in SCENARIOS:
            chosen = set(allowlist(scenario, window["t"]))
            if chosen & set(banned):
                raise AssertionError(f"Imputed or precomputed delta column entered {scenario}")
            missing = [column for column in chosen if column not in cleaned.columns]
            if missing:
                raise AssertionError(f"Allow-list columns missing after cleaning: {missing}")
    return cleaned, pd.DataFrame(log)


def choose_splits(labels):
    values, counts = np.unique(labels, return_counts=True)
    if len(values) < 2 or counts.min() < 2:
        return 0
    return int(min(5, counts.min()))


def _bootstrap_ci(y, pred, scorer, draws, seed_key):
    generator = np.random.default_rng(RANDOM_STATE + sum(ord(character) for character in seed_key) % 100000)
    y = np.asarray(y)
    pred = np.asarray(pred)
    point = scorer(y, pred)
    if len(y) < 5 or not np.isfinite(point):
        return point, np.nan, np.nan, 0
    samples = []
    for _ in range(draws):
        index = generator.integers(0, len(y), len(y))
        value = scorer(y[index], pred[index])
        if np.isfinite(value):
            samples.append(value)
    if len(samples) < max(50, draws // 5):
        return point, np.nan, np.nan, len(samples)
    low, high = np.quantile(samples, [0.025, 0.975])
    return point, float(low), float(high), len(samples)


def _paired_bootstrap_diff(y, model_pred, persistence_pred, labels, draws, seed_key):
    y = np.asarray(y)
    model_pred = np.asarray(model_pred)
    persistence_pred = np.asarray(persistence_pred)
    present = [label for label in labels if np.sum(y == label) > 0]
    if len(present) < 2:
        return np.nan, np.nan, np.nan, 0
    model_f1 = float(f1_score(
        y, model_pred, average="macro", labels=present, zero_division=0
    ))
    persistence_f1 = float(f1_score(
        y, persistence_pred, average="macro", labels=present, zero_division=0
    ))
    point = model_f1 - persistence_f1
    generator = np.random.default_rng(RANDOM_STATE + sum(ord(character) for character in seed_key) % 100000)
    samples = []
    for _ in range(draws):
        index = generator.integers(0, len(y), len(y))
        model_draw = float(f1_score(
            y[index], model_pred[index], average="macro", labels=present, zero_division=0
        ))
        persistence_draw = float(f1_score(
            y[index], persistence_pred[index], average="macro", labels=present, zero_division=0
        ))
        samples.append(model_draw - persistence_draw)
    return _interval(point, samples, draws)


def _aligned_paired_predictions(model_pooled, persistence_pooled):
    model = pd.DataFrame({
        "id": np.concatenate(model_pooled["id"]),
        "y": np.concatenate(model_pooled["y"]),
        "pred": np.concatenate(model_pooled["pred"]),
        "paired": np.concatenate(model_pooled["paired"]),
    })
    persistence = pd.DataFrame({
        "id": np.concatenate(persistence_pooled["id"]),
        "y": np.concatenate(persistence_pooled["y"]),
        "pred": np.concatenate(persistence_pooled["pred"]),
        "paired": np.concatenate(persistence_pooled["paired"]),
    })
    merged = model.merge(persistence, on="id", suffixes=("_model", "_persistence"))
    usable = (
        merged["paired_model"].to_numpy(dtype=bool)
        & merged["paired_persistence"].to_numpy(dtype=bool)
        & pd.notna(merged["pred_model"]).to_numpy()
        & pd.notna(merged["pred_persistence"]).to_numpy()
    )
    merged = merged.loc[usable]
    if not merged["y_model"].equals(merged["y_persistence"]):
        raise AssertionError("Aligned model and persistence outcomes differ")
    return (
        merged["y_model"].to_numpy(),
        merged["pred_model"].to_numpy(),
        merged["pred_persistence"].to_numpy(),
    )


def _labels_present(y, labels):
    return [label for label in labels if np.sum(np.asarray(y) == label) > 0]


def _macro_specificity(y, pred, labels):
    present = _labels_present(y, labels)
    if not present:
        return np.nan
    values = []
    for label in present:
        true_negative = np.sum((pred != label) & (y != label))
        false_positive = np.sum((pred == label) & (y != label))
        values.append(true_negative / (true_negative + false_positive) if true_negative + false_positive else np.nan)
    return float(np.nanmean(values))


def _safe_multiclass_auc(y, scores, labels):
    present = _labels_present(y, labels)
    if len(present) < 2 or scores is None:
        return np.nan
    matrix = np.asarray(scores, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != len(y):
        return np.nan
    ordered = sorted(present, key=str)
    columns = []
    for label in ordered:
        position = list(labels).index(label)
        if position >= matrix.shape[1]:
            return np.nan
        columns.append(position)
    used = matrix[:, columns]
    if not np.isfinite(used).all():
        return np.nan
    try:
        if len(ordered) == 2:
            return float(roc_auc_score(np.asarray(y) == ordered[1], used[:, 1]))
        return float(roc_auc_score(y, used, multi_class="ovr", average="macro", labels=ordered))
    except ValueError:
        return np.nan


def _integer_codes(values, labels):
    encoder = {label: index for index, label in enumerate(labels)}
    return np.array([encoder.get(value, -1) for value in values], dtype=int)


def _class_summary(y_codes, pred_codes, n_labels):
    f1_scores = []
    sensitivities = []
    specificities = []
    for label in range(n_labels):
        truth = y_codes == label
        support = int(truth.sum())
        if support == 0:
            continue
        called = pred_codes == label
        true_positive = int(np.count_nonzero(truth & called))
        false_positive = int(np.count_nonzero(~truth & called))
        true_negative = int(np.count_nonzero(~truth & ~called))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / support
        f1_scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
        sensitivities.append(recall)
        negatives = true_negative + false_positive
        specificities.append(true_negative / negatives if negatives else np.nan)
    return {
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else np.nan,
        "macro_sensitivity": float(np.mean(sensitivities)) if sensitivities else np.nan,
        "macro_specificity": float(np.nanmean(specificities)) if specificities else np.nan,
        "accuracy": float(np.mean(y_codes == pred_codes)) if len(y_codes) else np.nan,
    }


def _interval(point, samples, draws):
    samples = np.asarray(samples, dtype=float)
    samples = samples[np.isfinite(samples)]
    if not np.isfinite(point) or len(samples) < max(50, draws // 5):
        return point, np.nan, np.nan, int(len(samples))
    low, high = np.quantile(samples, [0.025, 0.975])
    return point, float(low), float(high), int(len(samples))


def summarize_multiclass(y, pred, scores, labels, seed_key, draws):
    labels = list(labels)
    y_codes = _integer_codes(y, labels)
    pred_codes = _integer_codes(pred, labels)
    point = _class_summary(y_codes, pred_codes, len(labels))
    point["macro_ovr_auc"] = _safe_multiclass_auc(y_codes, scores, list(range(len(labels))))
    point["balanced_accuracy"] = point["macro_sensitivity"]
    generator = np.random.default_rng(RANDOM_STATE + sum(ord(character) for character in seed_key) % 100000)
    collected = {name: [] for name in ("macro_f1", "macro_sensitivity", "macro_specificity", "accuracy", "macro_ovr_auc")}
    observed = len(y_codes)
    if observed >= 5:
        for _ in range(draws):
            index = generator.integers(0, observed, observed)
            summary = _class_summary(y_codes[index], pred_codes[index], len(labels))
            for name in ("macro_f1", "macro_sensitivity", "macro_specificity", "accuracy"):
                collected[name].append(summary[name])
            if scores is not None:
                collected["macro_ovr_auc"].append(
                    _safe_multiclass_auc(y_codes[index], np.asarray(scores)[index], list(range(len(labels))))
                )
    rows = {}
    for name in collected:
        estimate, low, high, used = _interval(point[name], collected[name], draws)
        rows[name] = estimate
        rows[f"{name}_ci_low"] = low
        rows[f"{name}_ci_high"] = high
        rows[f"{name}_bootstrap_draws"] = used
    rows["balanced_accuracy"] = point["balanced_accuracy"]
    return rows


def summarize_binary(y, pred, probability, seed_key, draws):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    probability = None if probability is None else np.asarray(probability, dtype=float)

    def rates(y_part, pred_part, prob_part):
        sensitivity = specificity = f1 = auc = np.nan
        positives = int(np.sum(y_part == 1))
        negatives = int(np.sum(y_part == 0))
        true_positive = int(np.sum((pred_part == 1) & (y_part == 1)))
        false_positive = int(np.sum((pred_part == 1) & (y_part == 0)))
        false_negative = positives - true_positive
        if positives:
            sensitivity = true_positive / positives
            precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
            f1 = 0.0 if precision + sensitivity == 0 else 2 * precision * sensitivity / (precision + sensitivity)
        if negatives:
            specificity = (negatives - false_positive) / negatives
        if prob_part is not None and positives and negatives and np.isfinite(prob_part).all():
            auc = float(roc_auc_score(y_part, prob_part))
        return sensitivity, specificity, f1, auc

    point = rates(y, pred, probability)
    generator = np.random.default_rng(RANDOM_STATE + sum(ord(character) for character in seed_key) % 100000)
    collected = [[] for _ in range(4)]
    if len(y) >= 5:
        for _ in range(draws):
            index = generator.integers(0, len(y), len(y))
            prob_part = None if probability is None else probability[index]
            for slot, value in enumerate(rates(y[index], pred[index], prob_part)):
                collected[slot].append(value)
    rows = {}
    for name, estimate, samples in zip(("sensitivity", "specificity", "f1", "roc_auc"), point, collected):
        value, low, high, used = _interval(estimate, samples, draws)
        rows[name] = value
        rows[f"{name}_ci_low"] = low
        rows[f"{name}_ci_high"] = high
        rows[f"{name}_bootstrap_draws"] = used
    return rows


def summarize_regression(y, pred, delta_t, seed_key, draws):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)

    def r2_of(y_part, pred_part):
        if len(y_part) < 3 or np.nanstd(y_part) == 0:
            return np.nan
        return r2_score(y_part, pred_part)

    def rmse_of(y_part, pred_part):
        return float(np.sqrt(mean_squared_error(y_part, pred_part)))

    def mae_of(y_part, pred_part):
        return float(mean_absolute_error(y_part, pred_part))

    rows = {"metric_family": "regression", "delta_t_months": delta_t}
    for name, scorer in (("r2", r2_of), ("rmse", rmse_of), ("mae", mae_of)):
        point, low, high, used = _bootstrap_ci(y, pred, scorer, draws, seed_key + name)
        rows[name] = point
        rows[f"{name}_ci_low"] = low
        rows[f"{name}_ci_high"] = high
        rows[f"{name}_bootstrap_draws"] = used
    rows["rmse_per_month"] = rows["rmse"] / delta_t if np.isfinite(rows["rmse"]) else np.nan
    rows["mae_per_month"] = rows["mae"] / delta_t if np.isfinite(rows["mae"]) else np.nan
    return rows


def _oversample(frame, labels, seed_key):
    generator = np.random.default_rng(RANDOM_STATE + sum(ord(character) for character in seed_key) % 9973)
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    target = int(counts.max())
    parts = []
    new_labels = []
    for class_label in classes:
        index = np.flatnonzero(labels == class_label)
        taken = generator.choice(index, size=target, replace=True)
        parts.append(frame.iloc[taken])
        new_labels.append(np.full(target, class_label))
    return pd.concat(parts, axis=0), np.concatenate(new_labels)


def _sample_weight(labels):
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    weights = {class_label: len(labels) / (len(classes) * count) for class_label, count in zip(classes, counts)}
    return np.array([weights[label] for label in labels], dtype=float)


def _make_classifier(name, classes, seed):
    if name == "Multinomial_Logistic" or name == "Logistic_Regression":
        return LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)
    if name == "Random_Forest":
        return RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=1
        )
    if name == "Support_Vector_Classifier":
        return SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=seed)
    if name == "Neural_Network_MLP":
        return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=seed)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=5)
    if name == "XGBoost":
        if len(classes) == 2:
            return XGBClassifier(
                n_estimators=100, max_depth=3, learning_rate=0.05,
                objective="binary:logistic", eval_metric="logloss",
                random_state=seed, n_jobs=1, tree_method="hist",
            )
        return XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05,
            objective="multi:softprob", num_class=len(classes), eval_metric="mlogloss",
            random_state=seed, n_jobs=1, tree_method="hist",
        )
    raise KeyError(name)


def _make_regressor(name, seed):
    if name == "Linear_Regression":
        return LinearRegression()
    if name == "Random_Forest_Regression":
        return RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1)
    if name == "Gradient_Boosting_Regression":
        return GradientBoostingRegressor(
            n_estimators=100, max_depth=2, learning_rate=0.05, random_state=seed
        )
    if name == "SVR":
        return SVR(kernel="rbf", C=1.0)
    if name == "MLP_Regression":
        return MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, random_state=seed)
    if name == "KNN_Regression":
        return KNeighborsRegressor(n_neighbors=5)
    raise KeyError(name)


def _score_matrix(model, features, classes):
    class_list = list(getattr(model, "classes_", classes))
    if hasattr(model, "predict_proba"):
        try:
            raw = model.predict_proba(features)
        except Exception:
            raw = None
        if raw is not None:
            scores = np.full((len(features), len(classes)), np.nan)
            for column, class_label in enumerate(class_list):
                scores[:, list(classes).index(class_label)] = raw[:, column]
            return scores
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(features))
        if raw.ndim == 1:
            scores = np.column_stack([-raw, raw])
            return scores
        scores = np.full((len(features), len(classes)), np.nan)
        for column, class_label in enumerate(class_list):
            scores[:, list(classes).index(class_label)] = raw[:, column]
        return scores
    return None


def _fit_classifier(name, train_x, train_y, test_x, classes, seed_key):
    """Fit on integer codes so every estimator sees the same class order."""
    classes = list(classes)
    encoder = {label: index for index, label in enumerate(classes)}
    inverse = {index: label for label, index in encoder.items()}
    encoded = np.array([encoder[label] for label in np.asarray(train_y)])
    if name in OVERSAMPLE_MODELS:
        train_x, encoded = _oversample(train_x, encoded, seed_key)
        model = _make_classifier(name, classes, RANDOM_STATE)
        if name == "KNN":
            model.set_params(n_neighbors=min(5, max(1, len(encoded) - 1)))
        model.fit(train_x, encoded)
    else:
        model = _make_classifier(name, classes, RANDOM_STATE)
        if name == "XGBoost":
            model.fit(train_x, encoded, sample_weight=_sample_weight(encoded))
        else:
            model.fit(train_x, encoded)
    predicted_codes = np.asarray(model.predict(test_x)).astype(int)
    predicted = np.array([inverse[int(code)] for code in predicted_codes], dtype=object)
    scores = _score_matrix(model, test_x, list(range(len(classes))))
    return predicted, scores


def _forward_ols(frame, outcome, criterion):
    remaining = list(frame.columns)
    selected = []

    def information(columns):
        if columns:
            design = sm.add_constant(frame[columns].to_numpy(dtype=float), has_constant="add")
        else:
            design = np.ones((len(frame), 1))
        fitted = sm.OLS(np.asarray(outcome, dtype=float), design).fit()
        return (fitted.aic if criterion == "aic" else fitted.bic)

    best = information([])
    while remaining and len(selected) < AIC_MAX_FEATURES:
        trials = []
        for candidate in remaining:
            try:
                trials.append((information(selected + [candidate]), candidate))
            except Exception:
                continue
        if not trials:
            break
        score, candidate = min(trials, key=lambda item: item[0])
        if score < best - 1e-6:
            selected.append(candidate)
            remaining.remove(candidate)
            best = score
        else:
            break
    return selected, best


def _predict_ols(train_x, train_y, test_x, columns):
    if columns:
        train_design = sm.add_constant(train_x[columns].to_numpy(dtype=float), has_constant="add")
        test_design = sm.add_constant(test_x[columns].to_numpy(dtype=float), has_constant="add")
    else:
        train_design = np.ones((len(train_x), 1))
        test_design = np.ones((len(test_x), 1))
    fitted = sm.OLS(np.asarray(train_y, dtype=float), train_design).fit()
    return np.asarray(fitted.predict(test_design), dtype=float)


def _screen_candidates(frame, labels):
    if frame.shape[1] == 0:
        return []
    scores = f_classif(frame.to_numpy(dtype=float), labels)[0]
    scores = np.nan_to_num(scores, nan=-1.0)
    order = np.argsort(scores)[::-1][: min(AIC_CANDIDATE_CAP, frame.shape[1])]
    return [frame.columns[index] for index in order]


def _forward_mnlogit(frame, labels, criterion):
    candidates = _screen_candidates(frame, labels)
    reduced = frame[candidates] if candidates else frame.iloc[:, 0:0]
    remaining = list(reduced.columns)
    selected = []
    codes = np.asarray(labels)

    def information(columns):
        if columns:
            design = sm.add_constant(reduced[columns].to_numpy(dtype=float), has_constant="add")
        else:
            design = np.ones((len(reduced), 1))
        fitted = sm.MNLogit(codes, design).fit(method="lbfgs", maxiter=60, disp=False)
        return fitted.aic if criterion == "aic" else fitted.bic

    try:
        best = information([])
    except Exception:
        return [], np.nan
    while remaining and len(selected) < AIC_MAX_FEATURES:
        trials = []
        for candidate in remaining:
            try:
                trials.append((information(selected + [candidate]), candidate))
            except Exception:
                continue
        if not trials:
            break
        score, candidate = min(trials, key=lambda item: item[0])
        if np.isfinite(score) and score < best - 1e-6:
            selected.append(candidate)
            remaining.remove(candidate)
            best = score
        else:
            break
    return selected, best


def _predict_mnlogit(train_x, train_y, test_x, columns, classes):
    codes = np.array([classes.index(label) for label in train_y])
    if columns:
        train_design = sm.add_constant(train_x[columns].to_numpy(dtype=float), has_constant="add")
        test_design = sm.add_constant(test_x[columns].to_numpy(dtype=float), has_constant="add")
    else:
        train_design = np.ones((len(train_x), 1))
        test_design = np.ones((len(test_x), 1))
    fitted = sm.MNLogit(codes, train_design).fit(method="lbfgs", maxiter=80, disp=False)
    probability = np.asarray(fitted.predict(test_design))
    predicted_codes = probability.argmax(axis=1)
    return np.array([classes[code] for code in predicted_codes]), probability


def _class_from_z(values, indicator, binary):
    numeric = pd.to_numeric(values, errors="coerce")
    labels = []
    for value in numeric:
        if not np.isfinite(value):
            labels.append(np.nan)
        elif binary and value <= -2:
            labels.append("Low_BMI_for_age" if indicator == "BAZ" else f"Deficit_{indicator}")
        elif binary:
            labels.append(NOT_LOW)
        elif value <= -3:
            labels.append(SEVERE[indicator])
        elif value <= -2:
            labels.append(MODERATE[indicator])
        else:
            labels.append(NOT_LOW)
    return pd.Series(labels, index=getattr(values, "index", None), dtype="object")


def _analysis_frame(cleaned, indicator, window, binary):
    current = Z_COLUMN[indicator][window["t"]]
    upcoming = Z_COLUMN[indicator][window["t_next"]]
    labels = _class_from_z(cleaned[upcoming], indicator, binary)
    current_labels = _class_from_z(cleaned[current], indicator, binary)
    frame = cleaned.copy()
    frame["outcome"] = labels.to_numpy()
    frame["current_class"] = current_labels.to_numpy()
    frame = frame.loc[frame["outcome"].notna()].reset_index(drop=True)
    if not frame["national_id"].is_unique:
        raise AssertionError("A child contributed more than one row to a window")
    return frame, upcoming


def _common_fields(window, indicator, scenario, model, n_children, n_splits, columns, outcome_level):
    return {
        "window": window["name"],
        "t_months": window["t"],
        "t_next_months": window["t_next"],
        "delta_t_months": interval_months(window),
        "indicator": indicator,
        "scenario": scenario,
        "who_growth_indices_same_as_s4": scenario == "S4_Zscore_Only",
        "model": model,
        "outcome_level": outcome_level,
        "n_children": n_children,
        "n_splits": n_splits,
        "n_predictors_submitted": len(columns),
        "predictors": ", ".join(columns),
        "ci_method": (
            f"Percentile interval from {BOOTSTRAP_DRAWS} child-level bootstrap draws "
            "of pooled out-of-fold predictions. Models were not refit inside the bootstrap."
        ),
    }


def run_strategy_1(cleaned, windows, draws, logger):
    metric_rows = []
    feature_rows = []
    failure_rows = []
    count_rows = []
    for window in windows:
        delta_t = interval_months(window)
        logger(f"Strategy 1 window {window['name']} (delta t = {delta_t} months)")
        for indicator in ("HAZ", "WAZ", "BAZ"):
            probe, _ = _analysis_frame(cleaned, indicator, window, binary=False)
            counts = probe["outcome"].value_counts()
            minimum = int(counts.min()) if len(counts) else 0
            binary = minimum < 2
            outcome_level = "three_class" if not binary else "binary_any_deficit_because_a_class_had_n_below_2"
            frame, target_column = _analysis_frame(cleaned, indicator, window, binary=binary)
            count_rows.append({
                "strategy": "strategy_1",
                "window": window["name"],
                "indicator": indicator,
                "outcome_level": outcome_level,
                "target_column": target_column,
                "n": len(frame),
                "class_counts": "; ".join(f"{label}={int(count)}" for label, count in frame["outcome"].value_counts().items()),
            })
            labels = [label for label in (
                [SEVERE[indicator], MODERATE[indicator], NOT_LOW]
                if not binary else
                [("Low_BMI_for_age" if indicator == "BAZ" else f"Deficit_{indicator}"), NOT_LOW]
            ) if label in set(frame["outcome"])]
            n_splits = choose_splits(frame["outcome"].to_numpy())
            if n_splits < 2:
                failure_rows.append({
                    "strategy": "strategy_1", "window": window["name"], "indicator": indicator,
                    "reason": "fewer than two children in a required class",
                })
                continue
            for scenario in SCENARIOS:
                columns = allowlist(scenario, window["t"])
                assert_no_future_predictors(
                    columns,
                    window["t"],
                    [target_column, Z_COLUMN[indicator][window["t_next"]]],
                )
                if target_column in columns:
                    raise AssertionError("Next-visit Z-score is a predictor")
                splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
                index = np.arange(len(frame))
                folds = list(splitter.split(index, frame["outcome"], frame["national_id"]))
                pooled = {
                    model: {"y": [], "pred": [], "score": [], "id": [], "paired": []}
                    for model in CLASSIFIERS
                }
                selected_folds = {"aic": [], "bic": []}
                for fold_number, (train_index, test_index) in enumerate(folds, start=1):
                    train_ids = set(frame.loc[train_index, "national_id"])
                    test_ids = set(frame.loc[test_index, "national_id"])
                    if train_ids & test_ids:
                        raise AssertionError("Train and test folds share a child")
                    train = frame.iloc[train_index]
                    test = frame.iloc[test_index]
                    processor = FoldPreprocessor().fit(train[list(columns)])
                    y_train = train["outcome"].to_numpy()
                    y_test = test["outcome"].to_numpy()
                    majority = pd.Series(y_train).mode(dropna=True).iloc[0]
                    pooled["Majority_baseline"]["y"].append(y_test)
                    pooled["Majority_baseline"]["pred"].append(np.full(len(test), majority, dtype=object))
                    pooled["Majority_baseline"]["id"].append(test["national_id"].to_numpy())
                    pooled["Majority_baseline"]["paired"].append(test["current_class"].notna().to_numpy())
                    pooled["Persistence_baseline"]["y"].append(y_test)
                    pooled["Persistence_baseline"]["pred"].append(test["current_class"].to_numpy())
                    pooled["Persistence_baseline"]["id"].append(test["national_id"].to_numpy())
                    pooled["Persistence_baseline"]["paired"].append(test["current_class"].notna().to_numpy())
                    for model_name in CLASSIFIERS:
                        if model_name in ("Majority_baseline", "Persistence_baseline"):
                            continue
                        scale = model_name in SCALE_MODELS
                        try:
                            train_x = processor.transform(train[list(columns)], scale=scale)
                            test_x = processor.transform(test[list(columns)], scale=scale)
                            if train_x.shape[1] == 0:
                                raise ValueError("no non-constant predictor in the training fold")
                            predicted, scores = _fit_classifier(
                                model_name, train_x, y_train, test_x, labels, f"{window['name']}-{model_name}-{fold_number}"
                            )
                        except Exception as error:
                            failure_rows.append({
                                "strategy": "strategy_1", "window": window["name"], "indicator": indicator,
                                "scenario": scenario, "model": model_name, "fold": fold_number,
                                "reason": str(error),
                            })
                            continue
                        pooled[model_name]["y"].append(y_test)
                        pooled[model_name]["pred"].append(np.asarray(predicted, dtype=object))
                        pooled[model_name]["score"].append(scores)
                        pooled[model_name]["id"].append(test["national_id"].to_numpy())
                        pooled[model_name]["paired"].append(test["current_class"].notna().to_numpy())
                    if scenario in STEPWISE_SCENARIOS:
                        train_x = processor.transform(train[list(columns)], scale=True)
                        test_x = processor.transform(test[list(columns)], scale=True)
                        code = np.array([labels.index(label) for label in y_train])
                        for criterion, key in (("aic", "MNLogit_AIC"), ("bic", "MNLogit_BIC")):
                            try:
                                chosen, score = _forward_mnlogit(train_x, code, criterion)
                                predicted, probability = _predict_mnlogit(train_x, y_train, test_x, chosen, labels)
                                selected_folds[criterion].append((
                                    fold_number, chosen, score, y_test, predicted,
                                    test["current_class"].notna().to_numpy(), probability,
                                ))
                            except Exception as error:
                                failure_rows.append({
                                    "strategy": "strategy_1_aic", "window": window["name"], "indicator": indicator,
                                    "scenario": scenario, "model": key, "fold": fold_number, "reason": str(error),
                                })
                for model_name in CLASSIFIERS:
                    if not pooled[model_name]["y"]:
                        continue
                    y_all = np.concatenate(pooled[model_name]["y"])
                    pred_all = np.concatenate(pooled[model_name]["pred"])
                    paired = np.concatenate(pooled[model_name]["paired"])
                    usable = np.asarray(pd.notna(pred_all))
                    if usable.sum() < 5:
                        continue
                    score_parts = pooled[model_name]["score"]
                    if score_parts and all(isinstance(part, np.ndarray) and part.ndim == 2 for part in score_parts):
                        stacked = np.vstack(score_parts)
                        if stacked.shape[0] == len(usable):
                            scores_all = stacked[np.asarray(usable, dtype=bool)]
                        else:
                            scores_all = None
                    else:
                        scores_all = None
                    summary = summarize_multiclass(
                        y_all[usable], pred_all[usable], scores_all, labels,
                        f"s1-{window['name']}-{indicator}-{scenario}-{model_name}", draws,
                    )
                    row = _common_fields(window, indicator, scenario, model_name, int(usable.sum()), n_splits, columns, outcome_level)
                    row.update(summary)
                    row["metric_family"] = "classification"
                    row["class_counts"] = count_rows[-1]["class_counts"]
                    if model_name != "Persistence_baseline" and paired[usable].sum() >= 5:
                        paired_y = y_all[usable][paired[usable]]
                        paired_pred = pred_all[usable][paired[usable]]
                        present = [label for label in labels if np.sum(paired_y == label) > 0]
                        row["paired_n"] = int(len(paired_y))
                        row["paired_macro_f1"] = float(f1_score(
                            paired_y, paired_pred, average="macro", labels=present, zero_division=0
                        )) if len(present) >= 2 else np.nan
                        aligned_y, aligned_model_pred, aligned_persistence_pred = _aligned_paired_predictions(
                            pooled[model_name], pooled["Persistence_baseline"]
                        )
                        if len(aligned_y) >= 5:
                            point, low, high, used = _paired_bootstrap_diff(
                                aligned_y,
                                aligned_model_pred,
                                aligned_persistence_pred,
                                labels,
                                draws,
                                f"s1-paired-{window['name']}-{indicator}-{scenario}-{model_name}",
                            )
                            row["paired_diff_point"] = point
                            row["paired_diff_ci_low"] = low
                            row["paired_diff_ci_high"] = high
                            row["paired_diff_bootstrap_draws"] = used
                    metric_rows.append(row)
                for criterion, model_name in (("aic", "MNLogit_AIC"), ("bic", "MNLogit_BIC")):
                    folds_done = selected_folds[criterion]
                    if not folds_done:
                        continue
                    y_all = np.concatenate([item[3] for item in folds_done])
                    pred_all = np.concatenate([item[4] for item in folds_done])
                    scores_all = np.vstack([item[6] for item in folds_done])
                    summary = summarize_multiclass(
                        y_all, pred_all, scores_all, labels,
                        f"s1-{criterion}-{window['name']}-{indicator}-{scenario}", draws,
                    )
                    row = _common_fields(window, indicator, scenario, model_name, len(y_all), n_splits, columns, outcome_level)
                    row.update(summary)
                    row["metric_family"] = "classification"
                    row["class_counts"] = count_rows[-1]["class_counts"]
                    metric_rows.append(row)
                    tally = {}
                    for _fold_number, chosen, score, _y, _pred, _paired, _probability in folds_done:
                        feature_rows.append({
                            "strategy": "strategy_1", "window": window["name"], "indicator": indicator,
                            "scenario": scenario, "criterion": criterion.upper(), "fold": _fold_number,
                            "n_features": len(chosen), "selected_features": ", ".join(chosen),
                            "information_criterion": score,
                        })
                        for feature in chosen:
                            tally[feature] = tally.get(feature, 0) + 1
                    for feature, times in sorted(tally.items()):
                        feature_rows.append({
                            "strategy": "strategy_1_frequency", "window": window["name"], "indicator": indicator,
                            "scenario": scenario, "criterion": criterion.upper(), "fold": "all",
                            "n_features": times, "selected_features": feature,
                            "information_criterion": times / len(folds_done),
                        })
    return pd.DataFrame(metric_rows), pd.DataFrame(feature_rows), pd.DataFrame(failure_rows), pd.DataFrame(count_rows)


def run_strategy_2(cleaned, windows, draws, logger):
    regression_rows = []
    classification_rows = []
    feature_rows = []
    failure_rows = []
    count_rows = []
    for window in windows:
        delta_t = interval_months(window)
        threshold = shift_threshold(delta_t)
        logger(f"Strategy 2 window {window['name']} (delta t = {delta_t}, threshold = {threshold:.2f})")
        for indicator in ("HAZ", "WAZ", "BAZ"):
            current = Z_COLUMN[indicator][window["t"]]
            upcoming = Z_COLUMN[indicator][window["t_next"]]
            delta = cleaned[upcoming] - cleaned[current]
            observed = delta.notna()
            frame = cleaned.loc[observed].copy().reset_index(drop=True)
            frame["delta_z"] = delta.loc[observed].to_numpy()
            frame["shift"] = (frame["delta_z"].abs() >= threshold).astype(int)
            frame["unscaled_shift"] = (frame["delta_z"].abs() >= REFERENCE_SHIFT).astype(int)
            if not frame["national_id"].is_unique:
                raise AssertionError("A child contributed more than one delta row")
            count_rows.append({
                "strategy": "strategy_2", "window": window["name"], "indicator": indicator,
                "delta_t_months": delta_t, "threshold_z": threshold,
                "n": len(frame),
                "n_velocity_matched_shift": int(frame["shift"].sum()),
                "n_unscaled_0_67": int(frame["unscaled_shift"].sum()),
                "target_definition": f"{upcoming} minus {current}",
            })
            n_splits = choose_splits(frame["shift"].to_numpy())
            if n_splits < 2:
                failure_rows.append({
                    "strategy": "strategy_2", "window": window["name"], "indicator": indicator,
                    "reason": "binary shift flag does not support cross-validation",
                })
                continue
            for scenario in ("S1_All_Data", "S5_Base_Only"):
                columns = allowlist(scenario, window["t"])
                assert_no_future_predictors(columns, window["t"], [upcoming])
                if upcoming in columns:
                    raise AssertionError("Future Z-score entered the delta model")
                if scenario == "S1_All_Data" and current not in columns:
                    raise AssertionError("The Z-score at the current visit is missing from S1")
                splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
                folds = list(splitter.split(np.arange(len(frame)), frame["shift"], frame["national_id"]))
                pooled_regression = {model: {"y": [], "pred": []} for model in list(REGRESSORS) + ["OLS_AIC", "OLS_BIC"]}
                pooled_class = {model: {"y": [], "pred": [], "prob": []} for model in BINARY_CLASSIFIERS}
                feature_folds = {"aic": [], "bic": []}
                for fold_number, (train_index, test_index) in enumerate(folds, start=1):
                    if set(frame.loc[train_index, "national_id"]) & set(frame.loc[test_index, "national_id"]):
                        raise AssertionError("Train and test folds share a child in Strategy 2")
                    train = frame.iloc[train_index]
                    test = frame.iloc[test_index]
                    processor = FoldPreprocessor().fit(train[list(columns)])
                    y_train = train["delta_z"].to_numpy(dtype=float)
                    y_test = test["delta_z"].to_numpy(dtype=float)
                    shift_train = train["shift"].to_numpy(dtype=int)
                    shift_test = test["shift"].to_numpy(dtype=int)
                    pooled_regression["Zero_change_baseline"]["y"].append(y_test)
                    pooled_regression["Zero_change_baseline"]["pred"].append(np.zeros(len(test)))
                    pooled_regression["Mean_baseline"]["y"].append(y_test)
                    pooled_regression["Mean_baseline"]["pred"].append(np.full(len(test), y_train.mean()))
                    majority = int(pd.Series(shift_train).mode().iloc[0])
                    majority_probability = np.full(len(test), shift_train.mean())
                    pooled_class["Majority_baseline"]["y"].append(shift_test)
                    pooled_class["Majority_baseline"]["pred"].append(np.full(len(test), majority))
                    pooled_class["Majority_baseline"]["prob"].append(majority_probability)
                    for model_name in REGRESSORS:
                        if model_name in ("Zero_change_baseline", "Mean_baseline"):
                            continue
                        scale = model_name in SCALE_MODELS
                        try:
                            train_x = processor.transform(train[list(columns)], scale=scale)
                            test_x = processor.transform(test[list(columns)], scale=scale)
                            if train_x.shape[1] == 0:
                                raise ValueError("no non-constant predictor")
                            model = _make_regressor(model_name, RANDOM_STATE)
                            if model_name == "KNN_Regression":
                                model.set_params(n_neighbors=min(5, max(1, len(train_x) - 1)))
                            model.fit(train_x, y_train)
                            predicted = np.asarray(model.predict(test_x), dtype=float)
                        except Exception as error:
                            failure_rows.append({
                                "strategy": "strategy_2_regression", "window": window["name"],
                                "indicator": indicator, "scenario": scenario, "model": model_name,
                                "fold": fold_number, "reason": str(error),
                            })
                            continue
                        pooled_regression[model_name]["y"].append(y_test)
                        pooled_regression[model_name]["pred"].append(predicted)
                    train_scaled = processor.transform(train[list(columns)], scale=True)
                    test_scaled = processor.transform(test[list(columns)], scale=True)
                    for criterion in ("aic", "bic"):
                        try:
                            chosen, score = _forward_ols(train_scaled, y_train, criterion)
                            predicted = _predict_ols(train_scaled, y_train, test_scaled, chosen)
                            pooled_regression[f"OLS_{criterion.upper()}"]["y"].append(y_test)
                            pooled_regression[f"OLS_{criterion.upper()}"]["pred"].append(predicted)
                            feature_folds[criterion].append((fold_number, chosen, score))
                        except Exception as error:
                            failure_rows.append({
                                "strategy": "strategy_2_aic", "window": window["name"], "indicator": indicator,
                                "scenario": scenario, "model": f"OLS_{criterion.upper()}", "fold": fold_number,
                                "reason": str(error),
                            })
                    for model_name in BINARY_CLASSIFIERS:
                        if model_name == "Majority_baseline":
                            continue
                        scale = model_name in SCALE_MODELS
                        try:
                            train_x = processor.transform(train[list(columns)], scale=scale)
                            test_x = processor.transform(test[list(columns)], scale=scale)
                            if len(np.unique(shift_train)) < 2:
                                raise ValueError("training fold has one class")
                            predicted, scores = _fit_classifier(
                                model_name, train_x, shift_train, test_x, [0, 1],
                                f"s2-{window['name']}-{model_name}-{fold_number}",
                            )
                            if scores is None:
                                probability = np.full(len(test), np.nan)
                            else:
                                probability = scores[:, 1]
                        except Exception as error:
                            failure_rows.append({
                                "strategy": "strategy_2_classification", "window": window["name"],
                                "indicator": indicator, "scenario": scenario, "model": model_name,
                                "fold": fold_number, "reason": str(error),
                            })
                            continue
                        pooled_class[model_name]["y"].append(shift_test)
                        pooled_class[model_name]["pred"].append(predicted.astype(int))
                        pooled_class[model_name]["prob"].append(probability)
                for model_name, store in pooled_regression.items():
                    if not store["y"]:
                        continue
                    y_all = np.concatenate(store["y"])
                    pred_all = np.concatenate(store["pred"])
                    summary = summarize_regression(
                        y_all, pred_all, delta_t,
                        f"s2r-{window['name']}-{indicator}-{scenario}-{model_name}", draws,
                    )
                    row = _common_fields(
                        window, indicator, scenario, model_name, len(y_all), n_splits, columns, "delta_z"
                    )
                    row.update(summary)
                    row["threshold_z"] = threshold
                    row["threshold_rule"] = (
                        "Not used. This row is the continuous delta-Z model and has no ROC-AUC."
                    )
                    if "roc_auc" in row:
                        raise AssertionError("A regression row received a classification metric")
                    regression_rows.append(row)
                for model_name, store in pooled_class.items():
                    if not store["y"]:
                        continue
                    y_all = np.concatenate(store["y"])
                    pred_all = np.concatenate(store["pred"])
                    prob_all = np.concatenate(store["prob"])
                    summary = summarize_binary(
                        y_all, pred_all, prob_all,
                        f"s2c-{window['name']}-{indicator}-{scenario}-{model_name}", draws,
                    )
                    row = _common_fields(
                        window, indicator, scenario, model_name, len(y_all), n_splits, columns,
                        "velocity_matched_shift",
                    )
                    row.update(summary)
                    row["metric_family"] = "classification"
                    row["threshold_z"] = threshold
                    row["threshold_rule"] = (
                        f"Positive when absolute delta Z is at least {threshold:.2f} "
                        f"over {delta_t} months, equal to {REFERENCE_SHIFT:.2f} Z per {REFERENCE_MONTHS:.0f} months."
                    )
                    row["n_positive"] = int(y_all.sum())
                    if "r2" in row or "rmse" in row or "mae" in row:
                        raise AssertionError("A classification row received a regression metric")
                    classification_rows.append(row)
                for criterion, folds_done in feature_folds.items():
                    tally = {}
                    for fold_number, chosen, score in folds_done:
                        feature_rows.append({
                            "strategy": "strategy_2", "window": window["name"], "indicator": indicator,
                            "scenario": scenario, "criterion": criterion.upper(), "fold": fold_number,
                            "n_features": len(chosen), "selected_features": ", ".join(chosen),
                            "information_criterion": score,
                        })
                        for feature in chosen:
                            tally[feature] = tally.get(feature, 0) + 1
                    for feature, times in sorted(tally.items()):
                        feature_rows.append({
                            "strategy": "strategy_2_frequency", "window": window["name"], "indicator": indicator,
                            "scenario": scenario, "criterion": criterion.upper(), "fold": "all",
                            "n_features": times, "selected_features": feature,
                            "information_criterion": times / max(len(folds_done), 1),
                        })
    return (
        pd.DataFrame(regression_rows),
        pd.DataFrame(classification_rows),
        pd.DataFrame(feature_rows),
        pd.DataFrame(failure_rows),
        pd.DataFrame(count_rows),
    )


def _fmt(estimate, low, high, digits=3):
    if estimate is None or not np.isfinite(estimate):
        return "Not estimable"
    text = f"{estimate:.{digits}f}"
    if low is None or high is None or not np.isfinite(low) or not np.isfinite(high):
        return text
    return f"{text} ({low:.{digits}f} to {high:.{digits}f})"


def _add_formatted(frame, pairs):
    result = frame.copy()
    for estimate, low, high, label in pairs:
        if estimate not in result.columns:
            continue
        result[label] = [
            _fmt(row[estimate], row[low], row[high])
            for _, row in result.iterrows()
        ]
    return result


def _plot_strategy_1(metrics, path):
    primary = metrics.loc[metrics["scenario"] == "S1_All_Data"].copy()
    if primary.empty:
        return
    models = [model for model in ("Persistence_baseline", "Majority_baseline", "Multinomial_Logistic", "Random_Forest", "XGBoost") if model in set(primary["model"])]
    indicators = [item for item in ("HAZ", "WAZ", "BAZ") if item in set(primary["indicator"])]
    windows = [item["name"] for item in WINDOWS if item["name"] in set(primary["window"])]
    figure, axes = plt.subplots(len(indicators), 1, figsize=(11, 3.2 * len(indicators)), sharex=True)
    if len(indicators) == 1:
        axes = [axes]
    colors = ["#666666", "#999999", "#0072B2", "#E69F00", "#009E73"]
    for axis, indicator in zip(axes, indicators):
        subset = primary.loc[primary["indicator"] == indicator]
        width = 0.15
        positions = np.arange(len(windows))
        for offset, (model, color) in enumerate(zip(models, colors)):
            values = []
            for window in windows:
                match = subset.loc[(subset["window"] == window) & (subset["model"] == model), "macro_f1"]
                values.append(float(match.iloc[0]) if len(match) else np.nan)
            axis.bar(positions + (offset - len(models) / 2) * width, values, width=width, label=model, color=color)
        axis.set_ylabel("Macro-F1")
        axis.set_ylim(0, 1)
        axis.set_title(indicator)
        axis.legend(ncol=3, fontsize=8, frameon=False)
    axes[-1].set_xticks(np.arange(len(windows)))
    axes[-1].set_xticklabels(windows, rotation=20, ha="right")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _plot_strategy_2(regression, path):
    primary = regression.loc[regression["scenario"] == "S1_All_Data"].copy()
    if primary.empty:
        return
    models = [model for model in ("Zero_change_baseline", "Mean_baseline", "Linear_Regression", "Random_Forest_Regression", "OLS_AIC") if model in set(primary["model"])]
    indicators = [item for item in ("HAZ", "WAZ", "BAZ") if item in set(primary["indicator"])]
    windows = [item["name"] for item in WINDOWS if item["name"] in set(primary["window"])]
    figure, axes = plt.subplots(1, len(indicators), figsize=(4.2 * len(indicators), 4), sharey=True)
    if len(indicators) == 1:
        axes = [axes]
    for axis, indicator in zip(axes, indicators):
        subset = primary.loc[primary["indicator"] == indicator]
        for model in models:
            values = []
            for window in windows:
                match = subset.loc[(subset["window"] == window) & (subset["model"] == model), "mae_per_month"]
                values.append(float(match.iloc[0]) if len(match) else np.nan)
            axis.plot(windows, values, marker="o", label=model)
        axis.set_title(indicator)
        axis.tick_params(axis="x", rotation=30)
        axis.set_ylabel("MAE per month (Z)")
    axes[-1].legend(fontsize=7, frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _data_analysis_blocks():
    """Methods text. Each item is (heading level or 0 for a body paragraph, text)."""
    return (
        (3, "Cohort, coding, and missing values"),
        (0,
         "The analysis unit was the child. The source table was data-oct.csv, with 504 rows and "
         "504 distinct national identifiers, and that file was not overwritten. Sex was taken from "
         "the source gender field: code 1 was a girl and code 2 was a boy. The analysis variable was "
         "an indicator that the child was a boy, and any other sex code was missing. Gestational age "
         "outside 20–45 weeks, birth order outside 1–20, and maternal age during pregnancy outside "
         "12–55 years were set to missing. Maternal underweight, gestational hypertension, and "
         "gestational diabetes are yes/no items in the source file. Code 1 was yes and code 2 was no. "
         "Code 3, and any other value, was missing. For maternal underweight this was one record; "
         "the same rule was applied to hypertension and gestational diabetes. A missingness indicator "
         "was stored for each of these seven baseline fields. Pregnancy-loss history and delivery type "
         "were left out of every model."),
        (0,
         "Stored Z-scores with an absolute value above 8 were set to missing before either outcome "
         "was built. Birth weight outside 400–6000 g, birth length outside 25–65 cm, and birth head "
         "circumference outside 25–60 cm were set to missing. Weight at 6, 12, 18, 24, 36, and 48 "
         "months outside 1000–35000 g, and length or height at those ages outside 45–140 cm, were set "
         "to missing. Head circumference at 15 days used the bounds 25–60 cm, and head circumference "
         "at 12 months used 30–60 cm. BMI was not recalculated. Columns whose names contained "
         "Imputation or DeltaZ were excluded from the predictors and from the outcomes. A missing "
         "predictor was filled only inside the training fold, with that fold’s median. A missing "
         "outcome was left missing and the child was omitted from that window. Linear interpolation "
         "between neighbouring visits, and addition of a category-specific mean change from 36 to 48 "
         "months, were not used, because both require a later measurement or a mean taken from "
         "children who already have that later measurement."),
        (3, "Outcomes"),
        (0,
         "Two tasks were analysed separately and were not scored with each other’s metrics. "
         "Strategy 1 classified the category of the next stored Z-score for height-for-age, "
         "weight-for-age, and BMI-for-age. The cuts were −3 and −2. A value at or below −3 was "
         "severe short stature, severe underweight, or severe low BMI-for-age. A value above −3 and "
         "at or below −2 was short stature, underweight, or moderate low BMI-for-age. A value above "
         "−2, including a high Z-score, was Not_low. The low BMI-for-age labels are BMI-for-age "
         "categories. A three-class model was fit only when every class contained at least two "
         "children. Otherwise the outcome was binary, Z at or below −2 versus Not_low, and the "
         "results table names that restriction. The 12-month height Z-score was ht_1y_zscore. Weight "
         "Z at 36 and 48 months was wt_3y_zscore and wt_4y_zscore. BMI-for-age Z at 48 months was "
         "BMI_4y_zscore."),
        (0,
         "Strategy 2 predicted delta Z, defined as the next original Z-score minus the original "
         "Z-score at the current age, and only when both values were observed. Delta Z was not "
         "imputed. The same windows were used: birth to 6 months, 6 to 12, 12 to 18, 18 to 24, "
         "24 to 36, and 36 to 48 months. The first four intervals are 6 months and the last two are "
         "12 months. The interval length is constant inside one window, so it was not entered as a "
         "covariate. A separate classifier labelled a large shift when the absolute change was at "
         "least 0.67 multiplied by the interval in months divided by 6. The threshold is therefore "
         "0.67 Z on a 6-month window and 1.34 Z on a 12-month window, which is the same monthly "
         "velocity. This threshold is a study rule. Each window kept at most one row per child."),
        (3, "Predictors"),
        (0,
         "Predictors for a visit at age t were an explicit list of columns whose registered age was "
         "t or earlier, together with the time-invariant baseline fields. Column names were not "
         "searched for an age token. The 36-month fields whose names contain the text 6m "
         "(ht_36m_zscore, BMI_36m_zscore, height_36m_cm, and weight_36m_g) enter only a window with "
         "t of at least 36 months. The next-visit Z-score was never a predictor of its own category "
         "or of its own change. The primary set, S1, contained the seven baseline fields, their "
         "missingness indicators, and raw height, raw weight, and Z-scores measured at or before t. "
         "S2 omitted Z-scores. S3 omitted the baseline fields. S4 used Z-scores only. S5 used the "
         "baseline fields and their missingness indicators only. S6 used raw height and weight only. "
         "S7 used raw height, raw weight, and head circumference measured at or before t. There is "
         "no weight-for-height column, so the list that had been called WHO growth indices is the "
         "same list as S4, and S4 was fit once. S1 is the primary predictor set. The other sets are "
         "sensitivity analyses. Strategy 2 was fit for S1 and S5 only."),
        (3, "Validation, preprocessing, and models"),
        (0,
         "Validation was stratified group cross-validation on the national identifier, with shuffling "
         "and random state 42. The number of folds was the smaller of 5 and the number of children "
         "in the smallest outcome class. A window was not fit when that number was below 2. The "
         "split was formed before imputation, scaling, removal of constant columns, class weights, "
         "oversampling, and feature selection. Inside each training fold, missing predictors were "
         "replaced by the training-fold median, columns with no variation in that fold were removed, "
         "and the training-fold mean and population standard deviation were stored. The held-out "
         "fold received those statistics. An observed value in the held-out fold was left unchanged. "
         "Standardisation was applied to logistic regression, the support-vector classifier, the "
         "multilayer perceptron, k-nearest neighbours, linear regression, support-vector regression, "
         "and the information-criterion models. The tree models were left unscaled."),
        (0,
         "Hyperparameters were fixed before the out-of-fold results were examined, and they were not "
         "searched. Logistic regression used balanced class weights and at most 500 iterations. The "
         "random-forest classifier used 200 trees and balanced class weights. The support-vector "
         "classifier used a radial-basis kernel, C = 1, and balanced class weights. The classifier "
         "and the regressor multilayer perceptrons used hidden layers of 64 and 32 units and at most "
         "200 iterations. k-nearest neighbours used k = 5, reduced only when the training fold had "
         "fewer rows. XGBoost classification used 100 trees, depth 3, and learning rate 0.05, with "
         "inverse-frequency sample weights. Random-forest regression used 200 trees. Gradient "
         "boosting used 100 trees, depth 2, and learning rate 0.05. Support-vector regression used "
         "a radial-basis kernel and C = 1. The multilayer perceptron and k-nearest neighbours were "
         "trained after random oversampling of the training fold up to the majority-class count. "
         "Class weights and oversampling were calculated from the training fold only."),
        (0,
         "Two reference rules were scored on the same folds. For Strategy 1, the majority baseline "
         "predicted the most common class in the training fold, and the persistence baseline "
         "predicted that the next category equalled the category at the current visit. Persistence "
         "was scored on children whose current Z-score was observed. For Strategy 2, the references "
         "were a prediction of zero change and a prediction of the training-fold mean change. "
         "Forward selection by AIC and by BIC was run on the training fold only, and only for S1 and "
         "S5. In Strategy 1 the search began with the 12 predictors that had the largest training-fold "
         "ANOVA F statistic and then added at most five by multinomial logistic regression. In "
         "Strategy 2 the search was ordinary least squares on the standardised training fold and "
         "again added at most five predictors. The model chosen in the training fold was applied to "
         "the held-out fold."),
        (3, "Summaries"),
        (0,
         "Strategy 1 reports macro-F1 and, where class scores were available, macro one-versus-rest "
         "ROC-AUC, together with macro sensitivity and macro specificity. Strategy 2 regression "
         "reports R², RMSE, and MAE, and also RMSE and MAE divided by the interval length in months. "
         "A negative R² means the predictions were worse than predicting the training-fold mean. "
         "Strategy 2 classification of the velocity-matched shift reports ROC-AUC, sensitivity, "
         "specificity, and F1. A regression row does not receive an area under the curve, and a "
         "classification row does not receive R². Intervals are the 2.5th and 97.5th percentiles of "
         "1000 bootstrap resamples of the pooled out-of-fold children. The models were not refit "
         "inside the bootstrap. For the Persistence comparison, model and Persistence predictions "
         "were aligned by child identifier. In each bootstrap draw, the same child-level resample "
         "index was applied to both predictions. Macro-F1 was calculated for the model and "
         "Persistence on that resample, and ΔF1 = F1model − F1Persistence was calculated. The "
         "2.5th and 97.5th percentiles of the paired ΔF1 distribution formed the 95% CI. A paired "
         "CI entirely above zero was evidence of model superiority; zero inside the interval did "
         "not establish statistical superiority. Separate CIs for the two methods were not used "
         "to decide superiority."),
    )


_MODEL_NAME = {
    "Multinomial_Logistic": "multinomial logistic regression",
    "MNLogit_AIC": "AIC multinomial logistic regression",
    "MNLogit_BIC": "BIC multinomial logistic regression",
    "Random_Forest": "random forest",
    "Support_Vector_Classifier": "support-vector classifier",
    "Neural_Network_MLP": "multilayer perceptron",
    "KNN": "k-nearest neighbours",
    "XGBoost": "XGBoost",
    "Linear_Regression": "linear regression",
    "OLS_AIC": "AIC linear regression",
    "OLS_BIC": "BIC linear regression",
    "Random_Forest_Regression": "random-forest regression",
    "Gradient_Boosting_Regression": "gradient boosting",
    "SVR": "support-vector regression",
    "MLP_Regression": "multilayer perceptron regression",
    "KNN_Regression": "k-nearest-neighbour regression",
    "Logistic_Regression": "logistic regression",
}
_WINDOW_NAME = {
    "birth_to_6m": "birth to 6 months",
    "m6_to_12m": "6 to 12 months",
    "m12_to_18m": "12 to 18 months",
    "m18_to_24m": "18 to 24 months",
    "m24_to_36m": "24 to 36 months",
    "m36_to_48m": "36 to 48 months",
}
_INDICATOR_NAME = {
    "HAZ": "height-for-age",
    "WAZ": "weight-for-age",
    "BAZ": "BMI-for-age",
}


def _nice_model(name):
    return _MODEL_NAME.get(str(name), str(name).replace("_", " "))


def _nice_window(name):
    return _WINDOW_NAME.get(str(name), str(name))


def _nice_indicator(name):
    return _INDICATOR_NAME.get(str(name), str(name))


def _task_phrase(window, indicator):
    return f"{_nice_indicator(indicator)} from {_nice_window(window)}"


def _results_and_conclusion(metrics, regression, classification):
    """Narrative Results and Conclusion computed from the out-of-fold tables."""
    if metrics.empty or regression.empty or classification.empty:
        empty = [(0, "The out-of-fold tables were empty, so no result is stated.")]
        return empty, empty
    baselines = {"Majority_baseline", "Persistence_baseline"}
    primary = metrics.loc[metrics["scenario"].eq("S1_All_Data")].copy()
    majority = primary.loc[primary["model"].eq("Majority_baseline")]
    tasks = list(majority.groupby(["window", "indicator"], sort=False).groups)
    n_values = majority["n_children"].astype(int)
    early = majority.loc[majority["window"].isin(["birth_to_6m", "m6_to_12m"]), "n_children"].astype(int)
    late = majority.loc[majority["window"].eq("m36_to_48m"), "n_children"].astype(int)
    highest_accuracy = majority.loc[majority["accuracy"].idxmax()]
    binary = primary.loc[primary["outcome_level"].astype(str).str.startswith("binary")]
    binary_tasks = binary.groupby(["window", "indicator"], sort=False).head(1)

    paired_gaps = []
    separated = []
    for window, indicator in tasks:
        group = primary.loc[primary["window"].eq(window) & primary["indicator"].eq(indicator)]
        persistence = group.loc[group["model"].eq("Persistence_baseline")]
        fitted = group.loc[~group["model"].isin(baselines) & group["paired_macro_f1"].notna()]
        if persistence.empty or fitted.empty:
            continue
        persistence_row = persistence.iloc[0]
        best = fitted.loc[fitted["paired_macro_f1"].idxmax()]
        gap = float(best["paired_diff_point"])
        intervals_separate = float(best["paired_diff_ci_low"]) > 0
        record = (window, indicator, best, persistence_row, gap)
        paired_gaps.append(record)
        if intervals_separate:
            separated.append(record)
    paired_gaps.sort(key=lambda item: item[4])

    s5_best = []
    s4_best = []
    for scenario, store in (("S5_Base_Only", s5_best), ("S4_Zscore_Only", s4_best)):
        subset = metrics.loc[metrics["scenario"].eq(scenario) & ~metrics["model"].isin(baselines)]
        for (_, _), group in subset.groupby(["window", "indicator"], sort=False):
            store.append(float(group["macro_f1"].max()))

    regression_primary = regression.loc[regression["scenario"].eq("S1_All_Data")]
    regression_models = regression_primary.loc[~regression_primary["model"].isin(["Mean_baseline", "Zero_change_baseline"])]
    regression_best = []
    for (window, indicator), group in regression_models.groupby(["window", "indicator"], sort=False):
        regression_best.append(group.loc[group["r2"].idxmax()])
    regression_above_zero = [row for row in regression_best if float(row["r2_ci_low"]) > 0]
    birth_regression = [
        row for row in regression_best if row["window"] == "birth_to_6m"
    ]

    classification_primary = classification.loc[classification["scenario"].eq("S1_All_Data")]
    classification_models = classification_primary.loc[~classification_primary["model"].eq("Majority_baseline")]
    classification_best = []
    for (window, indicator), group in classification_models.groupby(["window", "indicator"], sort=False):
        classification_best.append(group.loc[group["roc_auc"].idxmax()])
    classification_above = [row for row in classification_best if float(row["roc_auc_ci_low"]) > 0.5]
    stable_classification = [
        row for row in classification_above if int(row["n_positive"]) >= 50
    ]
    stable_classification.sort(key=lambda row: float(row["roc_auc"]), reverse=True)
    late_classification = [row for row in classification_best if row["window"] == "m36_to_48m"]

    binary_sentence = ""
    if not binary_tasks.empty:
        described = []
        for _, row in binary_tasks.iterrows():
            described.append(
                f"{_task_phrase(row['window'], row['indicator'])} ({row['class_counts']}; n={int(row['n_children'])})"
            )
        binary_sentence = (
            " One task was fit as a binary deficit indicator because one of the three classes contained fewer than two children: "
            + "; ".join(described)
            + "."
        )

    separated_sentences = []
    for window, indicator, best, persistence_row, _gap in separated:
        separated_sentences.append(
            f"For {_task_phrase(window, indicator)}, the {_nice_model(best['model'])} had macro-F1 "
            f"{best['macro_f1_fmt']} and {float(best['paired_macro_f1']):.3f} among children with an observed current category, "
            f"against persistence {persistence_row['macro_f1_fmt']} on {int(persistence_row['n_children'])} of {int(best['n_children'])} children. "
            f"The paired 95% CI for ΔF1 was {float(best['paired_diff_ci_low']):.3f} to {float(best['paired_diff_ci_high']):.3f}."
        )
    if separated_sentences:
        separation_text = " ".join(separated_sentences)
    else:
        separation_text = "No task had a paired 95% CI for ΔF1 entirely above zero."
    weakest = paired_gaps[0]
    weak_window, weak_indicator, _weak_best, weak_persistence, _weak_gap = weakest

    birth_bits = []
    for row in birth_regression:
        birth_bits.append(
            f"{_nice_indicator(row['indicator'])} {_nice_model(row['model'])} R² {row['r2_fmt']}, MAE {row['mae_fmt']}"
        )
    later_above = [row for row in regression_above_zero if row["window"] in {"m24_to_36m", "m36_to_48m"}]
    if later_above:
        later_text = " After 24 months, the interval lay above zero for " + "; ".join(
            f"{_task_phrase(row['window'], row['indicator'])} ({_nice_model(row['model'])}, R² {row['r2_fmt']}, n={int(row['n_children'])})"
            for row in later_above
        ) + "."
    else:
        later_text = " After 24 months, every best-model interval included zero."

    stable_bits = []
    for row in stable_classification[:3]:
        stable_bits.append(
            f"{_task_phrase(row['window'], row['indicator'])} {_nice_model(row['model'])} "
            f"{row['roc_auc_fmt']}, sensitivity {float(row['sensitivity']):.3f}, "
            f"{int(row['n_positive'])} of {int(row['n_children'])} children positive"
        )
    late_bits = []
    for row in late_classification:
        late_bits.append(
            f"{_nice_indicator(row['indicator'])} {int(row['n_positive'])}/{int(row['n_children'])} positive, "
            f"best sensitivity {float(row['sensitivity']):.3f}"
        )
    early_shift = classification_primary.loc[
        classification_primary["window"].eq("birth_to_6m") & classification_primary["model"].eq("Majority_baseline")
    ]

    results = [
        (0,
         "The estimates below are out-of-fold predictions for the primary predictor set, S1. "
         "Each interval is the 2.5th to 97.5th percentile of 1000 bootstrap resamples of those predictions. "
         "The tables in this report list S1. The Strategy 1 table shows its first 40 rows. "
         "Every model, scenario, and window is in Manuscript_ready_model_results.xlsx."),
        (0,
         f"A next Z-score was available for {int(early.min())} to {int(early.max())} children in the birth-to-6-month and 6-to-12-month windows, "
         f"and for {int(late.min())} to {int(late.max())} children from 36 to 48 months. "
         f"Across all 18 tasks the analysis size ranged from {int(n_values.min())} to {int(n_values.max())}. "
         f"Not_low was the majority class. Predicting that class produced an accuracy of "
         f"{float(highest_accuracy['accuracy']):.3f} for {_task_phrase(highest_accuracy['window'], highest_accuracy['indicator'])}, "
         f"with a macro-F1 of {highest_accuracy['macro_f1_fmt']}. "
         "Macro-F1 is the classification summary, because accuracy follows the size of the Not_low class."
         + binary_sentence),
        (0,
         f"Persistence predicts that the next category equals the current category, and it is scored only when the current Z-score was observed. "
         f"On that paired comparison the best fitted model had a higher macro-F1 in {sum(item[4] > 0 for item in paired_gaps)} of {len(paired_gaps)} tasks. "
         f"The paired 95% CI for ΔF1=F1model−F1Persistence lay entirely above zero in {len(separated)} "
         f"{'task' if len(separated) == 1 else 'tasks'}. {separation_text} "
         f"The largest advantage for persistence was {_task_phrase(weak_window, weak_indicator)}, "
         f"where persistence macro-F1 was {weak_persistence['macro_f1_fmt']}."),
        (0,
         "The baseline-only sensitivity set uses sex, gestational age, birth order, maternal age during pregnancy, "
         "maternal underweight, gestational hypertension, and gestational diabetes. "
         f"Its best macro-F1 across tasks ranged from {min(s5_best):.3f} to {max(s5_best):.3f}. "
         f"The best macro-F1 in the Z-score-only set ranged from {min(s4_best):.3f} to {max(s4_best):.3f}. "
         "The maternal and perinatal fields did not carry the classification on their own."),
        (0,
         f"Both Z-scores needed for a change were observed for {int(regression_primary.loc[regression_primary['window'].eq('birth_to_6m'), 'n_children'].min())} "
         f"to {int(regression_primary.loc[regression_primary['window'].eq('birth_to_6m'), 'n_children'].max())} children from birth to 6 months "
         f"and for {int(regression_primary.loc[regression_primary['window'].eq('m36_to_48m'), 'n_children'].min())} "
         f"to {int(regression_primary.loc[regression_primary['window'].eq('m36_to_48m'), 'n_children'].max())} children from 36 to 48 months. "
         "From birth to 6 months the best fits were " + "; ".join(birth_bits) + ". "
         f"The best-model R² interval lay above zero in {len(regression_above_zero)} of {len(regression_best)} tasks."
         + later_text
         + " A negative R² means the predictions were worse than the training-fold mean."),
        (0,
         "The large-shift flag uses 0.67 Z on a 6-month window and 1.34 Z on a 12-month window. "
         "From birth to 6 months the positive counts were "
         + ", ".join(
             f"{int(row['n_positive'])}/{int(row['n_children'])} for {_nice_indicator(row['indicator'])}"
             for _, row in early_shift.iterrows()
         )
         + ". "
         f"The best ROC-AUC had an interval entirely above 0.50 in {len(classification_above)} of {len(classification_best)} tasks. "
         "Where at least 50 children met the flag, the highest values were " + "; ".join(stable_bits) + ". "
         "From 36 to 48 months the counts were " + "; ".join(late_bits) + "."),
    ]
    if separated:
        separated_phrase = "; ".join(
            _task_phrase(window, indicator) for window, indicator, _best, _persistence, _gap in separated
        )
    else:
        separated_phrase = "no task"
    birth_r2 = [float(row["r2"]) for row in birth_regression]
    birth_mae = [float(row["mae"]) for row in birth_regression]
    late_height = next(row for row in late_classification if row["indicator"] == "HAZ")
    late_weight = next(row for row in late_classification if row["indicator"] == "WAZ")
    conclusion = [
        (0,
         "The next nutritional category in this file was largely the category already known at the current visit. "
         f"The paired 95% CI for ΔF1 lay entirely above zero in {len(separated)} of {len(paired_gaps)} tasks: {separated_phrase}. "
         "Sex, gestational age, birth order, maternal age, maternal underweight, gestational hypertension, and gestational diabetes did not recover the next category when used alone."),
        (0,
         f"The change in Z-score from birth to 6 months was partly predictable, with R² from {min(birth_r2):.3f} to {max(birth_r2):.3f} "
         f"and mean absolute error from {min(birth_mae):.3f} to {max(birth_mae):.3f} Z-score units. "
         f"In {len(regression_best) - len(regression_above_zero)} of {len(regression_best)} tasks the R² interval included zero or lay below it. "
         f"The large-shift flag was above chance in {len(classification_above)} of {len(classification_best)} tasks. "
         "Where at least 50 children met the flag, sensitivity of the best model remained between "
         f"{min(float(row['sensitivity']) for row in stable_classification):.3f} and {max(float(row['sensitivity']) for row in stable_classification):.3f}. "
         f"From 36 to 48 months, {int(late_height['n_positive'])} children met the height flag and {int(late_weight['n_positive'])} met the weight flag. "
         f"The best models for those two indicators had sensitivity {float(late_height['sensitivity']):.3f} and {float(late_weight['sensitivity']):.3f}."),
        (0,
         "These figures are internal validation on the 504 children in data-oct.csv. "
         "An external cohort, the growth reference used to create the stored Z-scores, and a documented sampling frame are still required before any clinical use. "
         "The 0.67 rule is a study threshold. This report does not claim TRIPOD+AI compliance for the study."),
    ]
    return results, conclusion


def _add_blocks(document, blocks):
    for level, text in blocks:
        if level:
            document.add_heading(text, level=level)
        else:
            document.add_paragraph(text)


def _write_report(output, metrics, regression, classification, features, counts):
    try:
        from docx import Document
        from docx.shared import Inches, Pt
    except ImportError:
        return
    document = Document()
    style = document.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    document.add_heading("Leakage-free prediction of next-visit growth status", level=1)
    document.add_paragraph(
        "This report replaces the rejected modeling output. Predictors for a visit at age t "
        "are an explicit list of columns whose registered age is t or earlier, plus the "
        "time-invariant baseline fields. No column was chosen by searching for an age token "
        "inside its name. The 36-month fields ht_36m_zscore, BMI_36m_zscore, height_36m_cm, "
        "and weight_36m_g contain the text 6m and were the columns the old token rule could "
        "pull into a 6-month model. They are now limited to windows with t of at least 36 months. "
        "Weight Z at 36 and 48 months and BMI-for-age Z at 48 months are the stored columns "
        "wt_3y_zscore, wt_4y_zscore, and BMI_4y_zscore."
    )
    document.add_heading("Data analysis", level=2)
    _add_blocks(document, _data_analysis_blocks())
    for image_name, caption in (
        ("strategy1_macro_f1_S1.png", "Figure. Out-of-fold macro-F1 for the primary predictor set. The persistence baseline predicts that the next category equals the category at the current visit."),
        ("strategy2_mae_per_month_S1.png", "Figure. Out-of-fold mean absolute error of delta Z, divided by the interval length in months."),
    ):
        image = output / image_name
        if image.exists():
            document.add_picture(str(image), width=Inches(6.4))
            document.add_paragraph(caption)
    results_blocks, conclusion_blocks = _results_and_conclusion(metrics, regression, classification)
    document.add_heading("Results", level=2)
    _add_blocks(document, results_blocks)
    if not metrics.empty:
        show = metrics.loc[metrics["scenario"] == "S1_All_Data", [
            "window", "indicator", "model", "n_children", "macro_f1_fmt", "macro_ovr_auc_fmt"
        ]].head(40) if "macro_f1_fmt" in metrics.columns else metrics.head(20)
        _add_table(document, show, "Strategy 1, primary predictor set, first rows")
    if not regression.empty and "r2_fmt" in regression.columns:
        show = regression.loc[regression["scenario"] == "S1_All_Data", [
            "window", "indicator", "delta_t_months", "model", "n_children", "r2_fmt", "rmse_fmt", "mae_fmt"
        ]]
        _add_table(document, show, "Strategy 2 regression, primary predictor set")
    if not classification.empty and "roc_auc_fmt" in classification.columns:
        show = classification.loc[classification["scenario"] == "S1_All_Data", [
            "window", "indicator", "delta_t_months", "threshold_z", "model", "n_children",
            "roc_auc_fmt", "sensitivity_fmt", "specificity_fmt", "f1_fmt"
        ]]
        _add_table(document, show, "Strategy 2 classification of the velocity-matched shift")
    if not features.empty:
        frequent = features.loc[features["fold"].astype(str).eq("all") & features["information_criterion"].ge(0.5)]
        if not frequent.empty:
            _add_table(
                document,
                frequent[["strategy", "window", "indicator", "scenario", "criterion", "selected_features", "information_criterion"]],
                "Features selected in at least half of the training folds",
            )
    document.add_heading("Conclusion", level=2)
    _add_blocks(document, conclusion_blocks)
    document.save(output / "Leakage_free_model_report.docx")


def _add_table(document, frame, title):
    document.add_heading(title, level=3)
    if frame.empty:
        document.add_paragraph("No rows.")
        return
    table = document.add_table(rows=1, cols=len(frame.columns))
    table.style = "Table Grid"
    for cell, name in zip(table.rows[0].cells, frame.columns):
        cell.text = str(name)
    for _, values in frame.iterrows():
        cells = table.add_row().cells
        for cell, value in zip(cells, values):
            cell.text = "" if pd.isna(value) else str(value)


def write_outputs(output, metrics, s1_features, s1_failures, s1_counts, regression, classification, s2_features, s2_failures, s2_counts, exclusions):
    output.mkdir(parents=True, exist_ok=True)
    metrics = _add_formatted(metrics, [
        ("macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "macro_f1_fmt"),
        ("macro_ovr_auc", "macro_ovr_auc_ci_low", "macro_ovr_auc_ci_high", "macro_ovr_auc_fmt"),
        ("macro_sensitivity", "macro_sensitivity_ci_low", "macro_sensitivity_ci_high", "macro_sensitivity_fmt"),
        ("macro_specificity", "macro_specificity_ci_low", "macro_specificity_ci_high", "macro_specificity_fmt"),
    ]) if not metrics.empty else metrics
    regression = _add_formatted(regression, [
        ("r2", "r2_ci_low", "r2_ci_high", "r2_fmt"),
        ("rmse", "rmse_ci_low", "rmse_ci_high", "rmse_fmt"),
        ("mae", "mae_ci_low", "mae_ci_high", "mae_fmt"),
    ]) if not regression.empty else regression
    classification = _add_formatted(classification, [
        ("roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", "roc_auc_fmt"),
        ("sensitivity", "sensitivity_ci_low", "sensitivity_ci_high", "sensitivity_fmt"),
        ("specificity", "specificity_ci_low", "specificity_ci_high", "specificity_fmt"),
        ("f1", "f1_ci_low", "f1_ci_high", "f1_fmt"),
    ]) if not classification.empty else classification
    if not regression.empty and "roc_auc" in regression.columns:
        raise AssertionError("Regression export contains ROC-AUC")
    if not classification.empty and "r2" in classification.columns:
        raise AssertionError("Classification export contains R2")
    metrics.to_csv(output / "strategy1_oof_metrics.csv", index=False)
    regression.to_csv(output / "strategy2_regression_metrics.csv", index=False)
    classification.to_csv(output / "strategy2_classification_metrics.csv", index=False)
    features = pd.concat([s1_features, s2_features], ignore_index=True)
    features.to_csv(output / "aic_bic_selected_features.csv", index=False)
    counts = pd.concat([s1_counts, s2_counts], ignore_index=True)
    counts.to_csv(output / "analysis_counts.csv", index=False)
    failures = pd.concat([s1_failures, s2_failures], ignore_index=True)
    failures.to_csv(output / "fit_failures.csv", index=False)
    exclusions.to_csv(output / "cleaning_log.csv", index=False)
    allow_rows = []
    for window in WINDOWS:
        for scenario in SCENARIOS:
            for column in allowlist(scenario, window["t"]):
                allow_rows.append({
                    "window": window["name"], "t_months": window["t"], "scenario": scenario,
                    "column": column,
                    "age_months": COLUMN_AGE.get(column, "time_invariant"),
                })
    allow_frame = pd.DataFrame(allow_rows)
    if any(
        isinstance(age, (int, float)) and age > t
        for age, t in zip(allow_frame["age_months"], allow_frame["t_months"])
    ):
        raise AssertionError("Allow-list export contains a future column")
    allow_frame.to_csv(output / "predictor_allowlists.csv", index=False)
    _plot_strategy_1(metrics, output / "strategy1_macro_f1_S1.png")
    _plot_strategy_2(regression, output / "strategy2_mae_per_month_S1.png")
    notes = pd.DataFrame({
        "item": [
            "Primary predictor set",
            "Baseline scenario",
            "Split",
            "Preprocessing",
            "Strategy 2 duration",
            "Metric separation",
            "BMI labels",
            "TRIPOD+AI",
        ],
        "statement": [
            "S1_All_Data is the primary set. Other scenarios are sensitivity analyses.",
            "S5 retains sex, gestational age, birth order, maternal age during pregnancy, maternal underweight, gestational hypertension, and gestational diabetes, plus a missingness indicator for each.",
            "Stratified group cross-validation on national_id, before imputation, scaling, filtering, oversampling, and feature selection.",
            "Median imputation, constant-column removal, and standardization are fit on the training fold only. No future visit is interpolated.",
            "Threshold is 0.67 Z on 6-month windows and 1.34 Z on 12-month windows. RMSE and MAE are also reported per month.",
            "Regression tables contain R2, RMSE, and MAE. Classification tables contain ROC-AUC, sensitivity, specificity, and F1.",
            "Severe_low_BMI_for_age and Moderate_low_BMI_for_age. Not_low means Z above -2, including high Z.",
            "The split and reporting support a TRIPOD+AI style methods section. Sampling, the Z-score reference, and study-administration items remain unresolved, so this file does not claim guideline compliance for the study.",
        ],
    })
    with pd.ExcelWriter(output / "Manuscript_ready_model_results.xlsx", engine="openpyxl") as writer:
        notes.to_excel(writer, sheet_name="Notes", index=False)
        allow_frame.to_excel(writer, sheet_name="Allowlists", index=False)
        metrics.to_excel(writer, sheet_name="Strategy1_metrics", index=False)
        regression.to_excel(writer, sheet_name="Strategy2_regression", index=False)
        classification.to_excel(writer, sheet_name="Strategy2_classification", index=False)
        features.to_excel(writer, sheet_name="AIC_BIC_features", index=False)
        counts.to_excel(writer, sheet_name="Analysis_counts", index=False)
        exclusions.to_excel(writer, sheet_name="Cleaning_log", index=False)
        if not failures.empty:
            failures.to_excel(writer, sheet_name="Fit_failures", index=False)
    _write_report(output, metrics, regression, classification, features, counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Leakage-free growth prediction")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--quick", action="store_true", help="Run two windows and 50 bootstrap draws")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_DRAWS)
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    test_allowlists()
    test_group_split()
    test_preprocessor_ignores_test_rows()
    print("Assertion checks passed: allow-lists, child-level split, and training-fold preprocessor.", flush=True)
    cleaned, exclusions = load_and_clean(args.data)
    print(f"Clean cohort: {cleaned['national_id'].nunique()} children, {cleaned.shape[1]} analysis columns.", flush=True)
    windows = list(WINDOWS)
    draws = args.bootstrap
    if args.quick:
        windows = [window for window in WINDOWS if window["name"] in {"birth_to_6m", "m24_to_36m"}]
        draws = min(draws, 50)
    started = time.perf_counter()

    def logger(message):
        print(message, flush=True)

    metrics, s1_features, s1_failures, s1_counts = run_strategy_1(cleaned, windows, draws, logger)
    regression, classification, s2_features, s2_failures, s2_counts = run_strategy_2(cleaned, windows, draws, logger)
    write_outputs(
        args.output, metrics, s1_features, s1_failures, s1_counts,
        regression, classification, s2_features, s2_failures, s2_counts, exclusions,
    )
    elapsed = time.perf_counter() - started
    print(f"Wrote results to {args.output} in {elapsed / 60:.1f} minutes.", flush=True)


if __name__ == "__main__":
    main()
