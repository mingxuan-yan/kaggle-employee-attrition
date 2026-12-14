"""Penalized additive logit with sparse pair tables for the stack."""

import json

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from .additive import tokens
from .features import coarse_codes


def design(fit, others, cats, selected_pairs):
    arrays, meta = tokens(fit, others)
    arrays = [a.astype(np.int32) for a in arrays]
    main_end = meta["n_tokens"]
    dimension = main_end
    if selected_pairs:
        coarse, cards = coarse_codes(fit, others, cats, bins=8)
        pair_cols = [[] for _ in arrays]
        for row in selected_pairs:
            i, j = row["indices"]
            for dest, a in zip(pair_cols, coarse):
                dest.append(a[:, i] * cards[j] + a[:, j] + dimension)
            dimension += cards[i] * cards[j]
        arrays = [np.column_stack([a] + p).astype(np.int32) for a, p in zip(arrays, pair_cols)]
    count = np.bincount(arrays[0].ravel(), minlength=dimension)
    # Precondition the optimization, without changing the ridge penalty on effects.
    scale = np.clip(np.sqrt(len(fit) / (count + 50)), 0.2, 50)
    scale[count == 0] = 0
    scale[0] = 0
    matrices = []
    for a in arrays:
        n, width = a.shape
        idx = a.ravel()
        mat = sparse.csr_matrix(
            (scale[idx], idx, np.arange(n + 1, dtype=np.int64) * width), shape=(n, dimension)
        )
        mat.eliminate_zeros()
        mat.sort_indices()
        matrices.append(mat)
    meta.update(scale=scale, main_end=main_end)
    return matrices, meta


def objective_factory(matrix, y, offset, scale, ridge, edge_a, edge_b, edge_weight, smoothing):
    y = np.asarray(y, dtype=float)
    offset = np.asarray(offset, dtype=float)
    n = len(y)
    last = {}

    def objective(coef):
        z = offset + matrix @ coef[:-1] + coef[-1]
        probability = expit(z)
        effects = scale * coef[:-1]
        loss = float(np.logaddexp(0, z).sum() - y @ z)
        gradient = np.asarray(matrix.T @ (probability - y)).ravel()
        penalty_gradient = ridge * effects
        loss += 0.5 * np.dot(ridge, effects * effects)
        if len(edge_a):
            diff = effects[edge_a] - effects[edge_b]
            loss += 0.5 * smoothing * np.dot(edge_weight, diff * diff)
            edge_gradient = smoothing * edge_weight * diff
            penalty_gradient += np.bincount(edge_a, weights=edge_gradient, minlength=len(effects))
            penalty_gradient -= np.bincount(edge_b, weights=edge_gradient, minlength=len(effects))
        gradient += scale * penalty_gradient
        result = np.r_[gradient, (probability - y).sum()] / n
        last.update(loss=loss / n, max_gradient=float(np.max(np.abs(result))))
        return loss / n, result

    return objective, last


def fit_model(matrix, y, offset, meta, settings, max_iter=220, verbose=True):
    ridge = np.full(matrix.shape[1], settings["pair_ridge"])
    ridge[: meta["main_end"]] = settings["ridge"]
    ridge[0] = 0
    objective, last = objective_factory(
        matrix,
        y,
        offset,
        meta["scale"],
        ridge,
        np.asarray(meta["edges_a"]),
        np.asarray(meta["edges_b"]),
        np.asarray(meta["edge_weights"]),
        settings["smooth"],
    )
    iteration = [0]

    def callback(_):
        iteration[0] += 1
        if verbose and iteration[0] % 40 == 0:
            print(json.dumps({"optimizer_iteration": iteration[0], **last}), flush=True)

    result = minimize(
        objective,
        np.zeros(matrix.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        callback=callback,
        options={"maxiter": max_iter, "maxcor": 20, "ftol": 1e-11, "gtol": 2e-7, "maxls": 30},
    )
    info = {
        "converged": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
        "max_gradient": float(np.max(np.abs(result.jac))),
        "objective": float(result.fun),
    }
    return result.x, info
