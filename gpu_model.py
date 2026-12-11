"""XGBoost regression of gpi_value from GPU specs, aware of duplicate specs.

The data holds many rows with identical feature values (one GPU model sold as
many boards), and those rows almost always share the same gpi_value. Treating
them as independent rows causes two problems:

1. Leaky validation: a random split puts copies of one spec in both train and
   validation. We therefore cross-validate with GroupKFold on a spec key, so
   every validation spec is unseen in training.
2. Over-weighting: popular specs dominate the loss. `dedupe` controls this.

At prediction time, specs seen in training can be answered exactly from a
lookup table; only unseen specs need the model (see `SpecAwareModel`).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

DATA_DIR = Path(__file__).resolve().parent / "data"
TARGET = "gpi_value"
ID = "id"

# Columns that define a GPU spec. int8_performance and multi_gpu are left out
# because they are entirely null in train.csv and test.csv.
SPEC_COLUMNS = [
    "cores", "tensor_cores", "rt_cores", "sm_count", "base_clock", "boost_clock",
    "memory_clock", "ram", "bus_width", "fp16_performance", "fp32_performance",
    "fp64_performance", "bf16_performance", "tf32_performance", "api_cuda",
]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(DATA_DIR / "train.csv"), pd.read_csv(DATA_DIR / "test.csv")


def raw_feature_columns(df: pd.DataFrame | None = None) -> list[str]:
    return SPEC_COLUMNS


def spec_key(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Stable key for identical specs. NaN == NaN, so equal missing patterns match."""
    text = df[columns].astype(str).agg("|".join, axis=1)
    return text.map(lambda s: hashlib.md5(s.encode()).hexdigest())


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw specs plus a few products/ratios that trees struggle to build alone.

    Missing inputs stay NaN (XGBoost routes NaN natively).
    """
    out = df[raw_feature_columns(df)].copy()
    out["mem_bandwidth"] = out["memory_clock"] * out["bus_width"]
    out["core_clock_product"] = out["cores"] * out["boost_clock"]
    out["fp64_fp32_ratio"] = out["fp64_performance"] / out["fp32_performance"]
    out["fp16_fp32_ratio"] = out["fp16_performance"] / out["fp32_performance"]
    out["cores_per_sm"] = out["cores"] / out["sm_count"]
    return out.replace([np.inf, -np.inf], np.nan)


def collapse_duplicates(df: pd.DataFrame, key: pd.Series) -> pd.DataFrame:
    """One row per unique spec; target = mean, `n_rows` = how many rows it had."""
    grouped = df.assign(_key=key.values).groupby("_key", sort=False)
    unique = grouped.first()
    unique[TARGET] = grouped[TARGET].mean()
    unique["n_rows"] = grouped.size()
    return unique.reset_index()


DEFAULT_PARAMS = dict(
    objective="reg:squarederror",
    learning_rate=0.03,
    max_depth=6,
    min_child_weight=1,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    tree_method="hist",
    n_jobs=-1,
    random_state=0,
)


def regression_report(y_true, y_pred) -> dict[str, float]:
    return dict(
        rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
        mae=float(mean_absolute_error(y_true, y_pred)),
        r2=float(r2_score(y_true, y_pred)),
    )


def prepare_training_set(
    train: pd.DataFrame, dedupe: bool, weight_power: float = 0.0
) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Return (X, y, sample_weight) honoring the duplicate-handling strategy.

    dedupe=True  -> one row per unique spec, weight = n_rows ** weight_power
                    (0 = every spec counts equally, 1 = same as keeping duplicates).
    dedupe=False -> raw rows, weight = 1.
    """
    if not dedupe:
        return add_features(train), train[TARGET], np.ones(len(train))
    key = spec_key(train, raw_feature_columns(train))
    unique = collapse_duplicates(train, key)
    weights = unique["n_rows"].to_numpy(dtype=float) ** weight_power
    return add_features(unique), unique[TARGET], weights


def cross_validate(
    train: pd.DataFrame,
    params: dict | None = None,
    dedupe: bool = True,
    weight_power: float = 0.0,
    log_target: bool = False,
    n_splits: int = 5,
    max_rounds: int = 3000,
    seed: int = 0,
) -> dict:
    """Spec-grouped CV. Validation specs are never present in the fold's training data.

    Metrics are reported per unique validation spec ("spec") and per original
    row ("row", popular specs counted by their duplicate count, like the test set).
    `best_rounds` is the mean early-stopping round across folds.
    """
    params = {**DEFAULT_PARAMS, **(params or {})}
    key = spec_key(train, raw_feature_columns(train))
    unique = collapse_duplicates(train, key)
    X_all, y_all = add_features(unique), unique[TARGET].to_numpy()
    rows = unique["n_rows"].to_numpy(dtype=float)
    weights_all = rows**weight_power if dedupe else None

    # Splitting at unique-spec level guarantees no spec straddles train/validation.
    # With dedupe=False the training side re-expands to all raw rows of its specs.
    folds = GroupKFold(n_splits=n_splits)
    rng = np.random.default_rng(seed)
    shuffle = rng.permutation(len(unique))  # GroupKFold is deterministic; shuffle for seed variety
    oof = np.full(len(unique), np.nan)
    best_rounds = []

    to_t = np.log1p if log_target else (lambda v: v)
    from_t = np.expm1 if log_target else (lambda v: v)

    raw_key = key.to_numpy()
    raw_X = add_features(train)
    raw_y = train[TARGET].to_numpy()
    unique_keys = unique["_key"].to_numpy()

    for tr_idx, va_idx in folds.split(shuffle, groups=shuffle):
        tr_idx, va_idx = shuffle[tr_idx], shuffle[va_idx]
        if dedupe:
            X_tr, y_tr, w_tr = X_all.iloc[tr_idx], y_all[tr_idx], weights_all[tr_idx]
        else:
            mask = np.isin(raw_key, unique_keys[tr_idx])
            X_tr, y_tr, w_tr = raw_X[mask], raw_y[mask], None
        model = xgb.XGBRegressor(
            **params, n_estimators=max_rounds, early_stopping_rounds=100
        )
        model.fit(
            X_tr, to_t(y_tr), sample_weight=w_tr,
            eval_set=[(X_all.iloc[va_idx], to_t(y_all[va_idx]))],
            verbose=False,
        )
        oof[va_idx] = from_t(model.predict(X_all.iloc[va_idx]))
        best_rounds.append(model.best_iteration + 1)

    oof = np.clip(oof, 0, None)  # gpi_value is non-negative
    return dict(
        spec=regression_report(y_all, oof),
        row=regression_report(np.repeat(y_all, rows.astype(int)), np.repeat(oof, rows.astype(int))),
        best_rounds=int(np.mean(best_rounds)),
        n_specs=len(unique),
        # Out-of-fold predictions, one per unique spec, for plotting/diagnostics.
        oof=pd.DataFrame({"y_true": y_all, "y_pred": oof, "n_rows": rows.astype(int)}).join(
            unique[SPEC_COLUMNS]
        ),
    )


@dataclass
class SpecAwareModel:
    """XGBoost model + exact lookup for specs already seen in training.

    Seen specs return the mean training target (rows with equal specs agree to
    ~0.003 on average). Unseen specs use the booster.
    """

    params: dict = field(default_factory=dict)
    n_rounds: int = 1000
    dedupe: bool = True
    weight_power: float = 0.0
    log_target: bool = False
    use_lookup: bool = True

    def fit(self, train: pd.DataFrame) -> "SpecAwareModel":
        self.columns_ = raw_feature_columns(train)
        key = spec_key(train, self.columns_)
        self.lookup_ = train.groupby(key.values)[TARGET].mean().to_dict()
        X, y, w = prepare_training_set(train, self.dedupe, self.weight_power)
        self.model_ = xgb.XGBRegressor(**{**DEFAULT_PARAMS, **self.params}, n_estimators=self.n_rounds)
        self.model_.fit(X, np.log1p(y) if self.log_target else y, sample_weight=w)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        pred = self.model_.predict(add_features(df))
        if self.log_target:
            pred = np.expm1(pred)
        pred = np.clip(pred, 0, None)
        if self.use_lookup:
            seen = spec_key(df, self.columns_).map(self.lookup_)
            pred = np.where(seen.notna(), seen.to_numpy(dtype=float), pred)
        return pred

    def is_seen(self, df: pd.DataFrame) -> np.ndarray:
        return spec_key(df, self.columns_).isin(self.lookup_).to_numpy()
