"""Ridge-regularized smooth interaction correction to the encoded offset."""

import json
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

MODULATORS = [
    "age",
    "monthly_income",
    "overtime_hours_per_week",
    "manager_support_score",
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "perceived_ai_job_risk",
]


def basis_metadata(fit, cats, selected_pairs):
    numeric = [c for c in fit if c not in cats]
    raw = fit[numeric].to_numpy(dtype=np.float64)
    mean, std = raw.mean(axis=0), raw.std(axis=0)
    std = np.maximum(std, 1e-8)
    terms = []
    for i in range(len(numeric)):
        terms += [("power", i, 2), ("power", i, 3)]
    terms += [("pair", i, j) for i, j in combinations(range(len(numeric)), 2)]
    for row in selected_pairs:
        a, b = row["features"]
        if a in numeric and b in numeric:
            i, j = numeric.index(a), numeric.index(b)
            terms += [("asymmetric", i, j), ("asymmetric", j, i)]
    for column in cats:
        levels = fit[column].value_counts(normalize=True)
        for level in sorted(levels.index[levels >= 0.01].tolist())[1:]:
            for numeric_column in MODULATORS:
                terms.append(("category", column, level, numeric.index(numeric_column)))
    return {"numeric": numeric, "mean": mean, "std": std, "terms": terms}


def design(frame, metadata, normalize=True):
    values = frame[metadata["numeric"]].to_numpy(dtype=np.float64)
    values = np.clip((values - metadata["mean"]) / metadata["std"], -5.0, 5.0)
    result = np.empty((len(frame), len(metadata["terms"])), dtype=np.float64)
    for j, term in enumerate(metadata["terms"]):
        kind = term[0]
        if kind == "power":
            result[:, j] = values[:, term[1]] ** term[2]
        elif kind == "pair":
            result[:, j] = values[:, term[1]] * values[:, term[2]]
        elif kind == "asymmetric":
            result[:, j] = values[:, term[1]] ** 2 * values[:, term[2]]
        else:
            result[:, j] = (frame[term[1]].to_numpy() == term[2]) * values[:, term[3]]
    if normalize:
        result -= metadata["center"]
        result /= metadata["scale"]
    return result


def predict(frame, margins, metadata, coefficients, chunk=20000):
    out = np.empty(len(frame))
    for start in range(0, len(frame), chunk):
        stop = min(start + chunk, len(frame))
        matrix = design(frame.iloc[start:stop], metadata)
        out[start:stop] = expit(margins[start:stop] + matrix @ coefficients[:-1] + coefficients[-1])
    return out


def fit(matrix, y, offset, ridge):
    count, dimensions = matrix.shape
    last, step = {}, [0]

    def objective(coefficients):
        z = offset + matrix @ coefficients[:-1] + coefficients[-1]
        residual = expit(z) - y
        loss = (
            np.logaddexp(0, z).sum()
            - y @ z
            + 0.5 * ridge * np.dot(coefficients[:-1], coefficients[:-1])
        ) / count
        gradient = np.r_[(matrix.T @ residual + ridge * coefficients[:-1]) / count, residual.mean()]
        last.update(objective=float(loss), max_gradient=float(np.max(np.abs(gradient))))
        return loss, gradient

    def callback(_):
        step[0] += 1
        if step[0] % 40 == 0:
            print(json.dumps({"ridge": ridge, "iteration": step[0], **last}), flush=True)

    result = minimize(
        objective,
        np.zeros(dimensions + 1),
        method="L-BFGS-B",
        jac=True,
        callback=callback,
        options={"maxiter": 200, "maxcor": 20, "ftol": 1e-11, "gtol": 1e-7, "maxls": 25},
    )
    return result.x, {
        "converged": bool(result.success),
        "iterations": int(result.nit),
        "message": str(result.message),
        "objective": float(result.fun),
        "max_gradient": float(np.max(np.abs(result.jac))),
    }
