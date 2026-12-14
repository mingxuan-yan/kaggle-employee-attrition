"""Per-level score updates estimated on disjoint calibration subsets."""

import numpy as np
import pandas as pd


def coding(X, a, bins):
    state = {}
    for c in X:
        values = X[c].iloc[a]
        card = values.nunique()
        if pd.api.types.is_numeric_dtype(values) and card > bins:
            boundaries = np.unique(
                np.quantile(values.to_numpy(dtype=float), np.linspace(0.0, 1.0, bins + 1)[1:-1])
            )
        else:
            boundaries = None
        levels = pd.Index(values.unique())
        state[c] = (levels, boundaries)
    return state


def encode(frame, state):
    exact, coarse = [], []
    for c, (levels, bounds) in state.items():
        code = levels.get_indexer(frame[c]).astype(np.int32)
        exact.append(code)
        coarse.append(
            np.searchsorted(bounds, frame[c], side="right").astype(np.int32)
            if bounds is not None
            else code
        )
    return dict(exact=exact, coarse=coarse)


def update_tables(encoded, prior, labels, state, rows, ridge, kind):
    p = prior[rows]
    h = p * (1 - p)
    r = labels[rows] - p
    r -= h * (r.sum() / h.sum())
    tables = []
    for (levels, bounds), codes in zip(state.values(), encoded[kind]):
        size = len(levels) if kind == "exact" or bounds is None else len(bounds) + 1
        x = codes[rows]
        mask = x >= 0
        U = np.bincount(x[mask], weights=r[mask], minlength=size)
        information = np.bincount(x[mask], weights=h[mask], minlength=size)
        v = U / (information + ridge)
        tables.append(np.r_[v, 0.0])
    return tables


def project(tables, codes, rows):
    return sum(t[c[rows]] for c, t in zip(codes, tables))


def fit(one, test, base, labels, state, parts, lam, kind):
    out = np.zeros(len(labels))
    test_pred = np.zeros(len(test["exact"][0]))
    saved = {}
    for mode in ["coarse", "exact"] if kind == "multi" else [kind]:
        w = 0.5 if kind == "multi" else 1.0
        models = []
        for a, b in parts:
            table = update_tables(one, base, labels, state, a, lam, mode)
            out[b] += w * project(table, one[mode], b)
            models.append(table)
        full = update_tables(one, base, labels, state, np.arange(len(labels)), lam, mode)
        test_pred += w * project(full, test[mode], slice(None))
        saved[mode] = dict(inner=models, full=full)
    return dict(val=out, test=test_pred), saved
