"""A one-step, regularized Newton approximation for conditional risk differences."""

import numpy as np
import pandas as pd
from scipy.special import expit

LINKS = [
    [
        "burnout_score",
        "manager_support_score",
        "engagement_score",
        "work_life_balance_score",
        "overtime_hours_per_week",
    ],
    ["monthly_income", "job_level", "total_working_years", "age", "job_role"],
    ["salary_hike_pct", "performance_rating", "last_review_score", "years_since_promotion"],
    ["years_at_company", "total_working_years", "num_prior_companies", "years_since_promotion"],
    ["job_role", "department", "overtime_hours_per_week", "business_travel_days_per_year"],
    ["work_mode", "commute_minutes", "work_life_balance_score", "engagement_score"],
    ["uses_ai_tools_at_work", "perceived_ai_job_risk", "job_level", "manager_support_score"],
    ["stock_option_level", "business_travel_days_per_year", "engagement_score"],
]

KEYS = ["level", "risk", "focused", "broad", "joint"]


def moment(c, x, res, h, n):
    den = np.bincount(c, weights=h, minlength=n)
    hx = np.bincount(c, weights=h * x, minlength=n)
    mean = hx / np.maximum(den, 1e-12)
    centered = x - mean[c]
    U = np.bincount(c, weights=centered * res, minlength=n)
    information = np.bincount(c, weights=centered * centered * h, minlength=n)
    return U, information, mean


def encode_context(frame, margin, numeric, mu=None, sd=None):
    X = np.vstack(
        [frame[k].to_numpy(dtype=float) for k in numeric] + [np.asarray(margin, dtype=float)]
    )
    if mu is None:
        mu = X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True).clip(min=1e-5)
    return np.clip((X - mu) / sd, -4.0, 4.0), mu, sd


def fit(frame, margin, y):
    numeric = [c for c in frame if pd.api.types.is_numeric_dtype(frame[c])]
    X, mu, sd = encode_context(frame, margin, numeric)
    p = expit(margin)
    r = y - p
    h = p * (1 - p)
    fields = {}
    for col in frame:
        code, levels = pd.factorize(frame[col], sort=False)
        assert (code >= 0).all()
        n = len(levels)
        U = np.bincount(code, weights=r, minlength=n)
        information = np.bincount(code, weights=h, minlength=n)
        groups = {}
        for j, name in enumerate(numeric + ["risk"]):
            if name == col:
                continue
            active = any(col in group and name in group for group in LINKS)
            groups[j] = (*moment(code, X[j], r, h, n), active)
        fields[col] = (levels, U, information, groups)
    return dict(numeric=numeric, mu=mu, sd=sd, fields=fields)


def predict(state, frame, margin, ridges):
    X, _, _ = encode_context(frame, margin, state["numeric"], state["mu"], state["sd"])
    result = {f"{name}_{ridge}": np.zeros(len(frame)) for name in KEYS for ridge in ridges}
    for col, (levels, U, information, groups) in state["fields"].items():
        c = pd.Index(levels).get_indexer(frame[col])
        for level in ridges:
            result[f"level_{level}"] += np.r_[U / (information + level), 0.0][c]
        for j, (g, den, mean, active) in groups.items():
            x = X[j] - np.r_[mean, 0.0][c]
            for level in ridges:
                delta = x * np.r_[g / (den + level), 0.0][c]
                if j == len(state["numeric"]):
                    result[f"risk_{level}"] += delta
                else:
                    result[f"broad_{level}"] += delta
                    if active:
                        result[f"focused_{level}"] += delta
    for level in ridges:
        result[f"joint_{level}"] = (
            result[f"level_{level}"] + result[f"risk_{level}"] + result[f"focused_{level}"]
        )
    return result
