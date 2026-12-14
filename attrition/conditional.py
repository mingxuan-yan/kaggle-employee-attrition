"""Cross-fit category-specific residual effects conditional on a fold-local GLM."""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import value_keys


def raw_glm(frame, cats):
    nums = [c for c in frame if c not in cats]
    transform = ColumnTransformer(
        [
            ("num", StandardScaler(), nums),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ]
    )
    return make_pipeline(
        transform, LogisticRegression(C=0.1, solver="newton-cholesky", max_iter=100, tol=1e-8)
    )


def objective(theta, codes, margin, y, ridge):
    eta = margin + theta[codes]
    return float(np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * ridge * np.dot(theta, theta))


def gradient_hessian(theta, codes, margin, y, ridge):
    p = expit(margin + theta[codes])
    gradient = np.bincount(codes, weights=p - y, minlength=len(theta)) + ridge * theta
    diagonal = np.bincount(codes, weights=p * (1 - p), minlength=len(theta)) + ridge
    return gradient, diagonal


def fit_group_effects(codes, margin, y, size, ridge=20.0, max_iter=30, tolerance=1e-6):
    """Strictly convex, diagonal Newton solve with Armijo backtracking."""
    codes, margin, y = (
        np.asarray(codes, dtype=np.int64),
        np.asarray(margin, dtype=float),
        np.asarray(y, dtype=float),
    )
    assert ridge > 0 and len(codes) == len(y) == len(margin) and np.isfinite(margin).all()
    assert np.isin(y, [0.0, 1.0]).all() and (codes >= 0).all() and (codes < size).all()
    theta = np.zeros(size)
    old = objective(theta, codes, margin, y, ridge)
    for iteration in range(max_iter):
        gradient, diagonal = gradient_hessian(theta, codes, margin, y, ridge)
        if np.max(np.abs(gradient)) < tolerance:
            return theta, {
                "iterations": iteration,
                "gradient_max": float(np.max(np.abs(gradient))),
                "converged": True,
            }
        direction = -gradient / diagonal
        slope, step = float(gradient @ direction), 1.0
        for _ in range(35):
            proposed = theta + step * direction
            new = objective(proposed, codes, margin, y, ridge)
            if new <= old + 1e-4 * step * slope + 1e-9:
                break
            step *= 0.5
        else:
            raise RuntimeError("Residual encoder line search failed")
        theta, old = proposed, new
    gradient, _ = gradient_hessian(theta, codes, margin, y, ridge)
    converged = bool(np.max(np.abs(gradient)) < tolerance * 10)
    if not converged:
        raise RuntimeError(f"Residual encoder did not converge: {np.max(np.abs(gradient))}")
    return theta, {
        "iterations": max_iter,
        "gradient_max": float(np.max(np.abs(gradient))),
        "converged": converged,
    }


def apply_effects(codes, theta):
    codes = np.asarray(codes, dtype=np.int64)
    result = np.zeros(len(codes))
    known = (codes >= 0) & (codes < len(theta))
    result[known] = theta[codes[known]]
    return result


def crossfit_residual_features(
    fit, labels, others, cats, seed, ridge=20.0, n_splits=5, progress=None
):
    y = np.asarray(labels, dtype=float)
    # No target-screened pair selection is used in these new encodings.
    keys, names, _ = value_keys(fit, others, cats, selected_pairs=[])
    outputs = [np.empty((len(frame), len(names)), dtype=np.float32) for frame in [fit] + others]
    codes, levels, other_codes = [], [], []
    for j in range(len(names)):
        c, vocab = pd.factorize(keys[0][j], sort=False, use_na_sentinel=False)
        codes.append(c)
        levels.append(vocab)
        other_codes.append([pd.Index(vocab).get_indexer(k[j]) for k in keys[1:]])
    splits = list(KFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y))))
    logs, inner_models = [], []
    for inner, (a, b) in enumerate(splits):
        model = raw_glm(fit.iloc[a], cats)
        model.fit(fit.iloc[a], y[a])
        margin = model.decision_function(fit.iloc[a])
        inner_models.append(model)
        diag = []
        for j, c in enumerate(codes):
            theta, info = fit_group_effects(c[a], margin, y[a], len(levels[j]), ridge=ridge)
            outputs[0][b, j] = apply_effects(c[b], theta)
            diag.append(info)
        logs.append(
            {
                "inner_fold": inner,
                "fit_rows": len(a),
                "hold_rows": len(b),
                "max_iterations": max(d["iterations"] for d in diag),
                "max_gradient": max(d["gradient_max"] for d in diag),
            }
        )
        if progress:
            progress(logs[-1])
    model = raw_glm(fit, cats)
    model.fit(fit, y)
    margin = model.decision_function(fit)
    mappings, full_diag = [], []
    for j, c in enumerate(codes):
        theta, info = fit_group_effects(c, margin, y, len(levels[j]), ridge=ridge)
        mappings.append({"levels": levels[j], "theta": theta})
        full_diag.append(info)
        for k, c_other in enumerate(other_codes[j], start=1):
            outputs[k][:, j] = apply_effects(c_other, theta)
    assert all(np.isfinite(a).all() for a in outputs)
    metadata = {
        "names": [n + "__conditional_logit" for n in names],
        "ridge": ridge,
        "seed": seed,
        "inner_folds": logs,
        "full_max_gradient": max(d["gradient_max"] for d in full_diag),
        "full_max_iterations": max(d["iterations"] for d in full_diag),
        "training_features": "label-independent inner KFold; refit raw GLM and group effects in each fit split",
        "inference_features": "raw GLM and group effects fitted on all outer-training rows only",
    }
    state = {
        "model": model,
        "mappings": mappings,
        "inner_models": inner_models,
        "key_reference": fit,
        "cats": cats,
        "metadata": metadata,
    }
    return outputs, metadata, state


def transform_residual_features(state, frames):
    keys, names, _ = value_keys(state["key_reference"], frames, state["cats"], selected_pairs=[])
    assert [n + "__conditional_logit" for n in names] == state["metadata"]["names"]
    result = []
    for keyset in keys[1:]:
        parts = []
        for key, mapping in zip(keyset, state["mappings"]):
            code = pd.Index(mapping["levels"]).get_indexer(key)
            parts.append(apply_effects(code, mapping["theta"]))
        result.append(np.column_stack(parts).astype(np.float32))
    return result


def corrected_offset(arrays, old, y):
    scaler = StandardScaler()
    fit = scaler.fit_transform(np.column_stack([old["fit"], arrays[0]]).astype(np.float64))
    model = LogisticRegression(C=0.1, solver="newton-cholesky", max_iter=100, tol=1e-8)
    model.fit(fit, y)
    margins = {"fit": model.decision_function(fit)}
    del fit
    for j, k in enumerate(("val", "test"), start=1):
        margins[k] = model.decision_function(scaler.transform(np.column_stack([old[k], arrays[j]])))
    return margins, {"scaler": scaler, "model": model}
