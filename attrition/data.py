"""Official CSV schema, ID validation and initial logistic offset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler


def load_data(folder: Path, positive_label: str | None):
    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")
    sample = pd.read_csv(folder / "sample_submission.csv")
    targets = list(set(train.columns) - set(test.columns))
    if len(targets) != 1:
        raise ValueError(f"Expected one target absent from test, got {targets}")
    target = targets[0]
    ids = [c for c in sample.columns if c != target]
    if target not in sample or len(ids) != 1:
        raise ValueError("Expected a binary submission with one ID and one target column")
    id_col = ids[0]
    for label, frame in (("train", train), ("test", test), ("sample", sample)):
        if id_col not in frame or frame[id_col].isna().any() or not frame[id_col].is_unique:
            raise ValueError(f"Invalid or duplicate IDs in {label}")
    if set(train[id_col]) & set(test[id_col]):
        raise ValueError("Train and test IDs overlap; inspect data before training")
    if set(test[id_col]) != set(sample[id_col]) or len(test) != len(sample):
        raise ValueError("Sample IDs do not match test IDs")
    if train[target].isna().any() or train[target].nunique() != 2:
        raise ValueError("Target must be non-missing and binary")
    if positive_label is not None:
        if positive_label not in set(train[target].astype(str)):
            raise ValueError("Requested positive label is not present")
        y = (train[target].astype(str) == positive_label).astype("int8")
    elif set(train[target].unique()) <= {0, 1}:
        y = train[target].astype("int8")
    else:
        raise ValueError("Non-numeric target: specify --positive-label explicitly")
    features = [c for c in test.columns if c != id_col]
    if set(features) != set(train.columns) - {id_col, target}:
        raise ValueError("Train/test feature columns differ")
    X, X_test = train[features].copy(), test[features].copy()
    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(X[c])]
    for c in features:
        if c in categorical:
            for frame in (X, X_test):
                frame[c] = frame[c].astype("string").fillna("__MISSING__").astype(object)
        else:
            for frame in (X, X_test):
                frame[c] = pd.to_numeric(frame[c], errors="raise").replace(
                    [np.inf, -np.inf], np.nan
                )
    return train, test, sample, X, X_test, y, categorical, target, id_col


def make_linear_model(kind, X_fit, cats, args):
    nums = [c for c in X_fit if c not in cats]
    numeric_steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if kind == "spline":
        numeric_steps.append(
            (
                "spline",
                SplineTransformer(
                    n_knots=6,
                    degree=3,
                    include_bias=False,
                    extrapolation="linear",
                    sparse_output=True,
                ),
            )
        )
    numeric_steps.append(("scale", StandardScaler(with_mean=False)))
    preprocessing = ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), nums),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cats),
        ],
        sparse_threshold=1.0,
    )
    return Pipeline(
        [
            ("preprocess", preprocessing),
            ("model", LogisticRegression(C=args.logistic_c, max_iter=1000, solver="lbfgs")),
        ]
    )
