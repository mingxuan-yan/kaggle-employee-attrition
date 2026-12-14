"""Multi-scale logistic offset and domain-conditioned residual coordinates."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def encoded_offset(matrices, raw_margin, indices, labels):
    scaler = StandardScaler()
    fit = np.column_stack([raw_margin["fit"], matrices["fit"][:, indices]]).astype(np.float64)
    fit = scaler.fit_transform(fit)
    model = LogisticRegression(C=0.1, solver="newton-cholesky", max_iter=100, tol=1e-8)
    model.fit(fit, labels)
    result = {"fit": model.decision_function(fit)}
    del fit
    for split in ("val", "test"):
        result[split] = np.empty(len(matrices[split]))
        for start in range(0, len(matrices[split]), 50000):
            end = start + 50000
            data = np.column_stack(
                [raw_margin[split][start:end], matrices[split][start:end, indices]]
            ).astype(np.float64)
            result[split][start:end] = model.decision_function(scaler.transform(data))
    return result, {"scaler": scaler, "model": model, "indices": indices}


RELATIONSHIPS = {
    "burnout_score": [
        "overtime_hours_per_week",
        "manager_support_score",
        "commute_minutes",
        "perceived_ai_job_risk",
        "work_mode",
    ],
    "work_life_balance_score": [
        "overtime_hours_per_week",
        "burnout_score",
        "commute_minutes",
        "work_mode",
    ],
    "engagement_score": [
        "manager_support_score",
        "work_life_balance_score",
        "burnout_score",
        "performance_rating",
        "last_review_score",
    ],
    "salary_hike_pct": ["performance_rating", "last_review_score", "job_level"],
    "monthly_income": ["age", "job_level", "total_working_years", "job_role", "education_level"],
}


def residual_coordinates(fit, others):
    assert "attrition" not in fit.columns
    output = [[] for _ in [fit] + others]
    models = {}
    names = []
    for target, columns in RELATIONSHIPS.items():
        cats = [c for c in columns if not pd.api.types.is_numeric_dtype(fit[c])]
        nums = [c for c in columns if c not in cats]
        transform = ColumnTransformer(
            [
                ("num", StandardScaler(), nums),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
            ]
        )
        model = make_pipeline(transform, Ridge(alpha=10.0))
        values = np.log1p(fit[target]) if target == "monthly_income" else fit[target]
        model.fit(fit[columns], values)
        raw = []
        for frame in [fit] + others:
            actual = np.log1p(frame[target]) if target == "monthly_income" else frame[target]
            raw.append(actual.to_numpy() - model.predict(frame[columns]))
        center, scale = float(raw[0].mean()), max(float(raw[0].std()), 1e-6)
        for dest, resid in zip(output, raw):
            z = np.clip((resid - center) / scale, -8, 8)
            dest.extend([z, np.abs(z), z * z])
        models[target] = {
            "pipeline": model,
            "center": center,
            "scale": scale,
            "predictors": columns,
        }
        names.extend([target + "__structural_" + suffix for suffix in ("z", "abs", "square")])
    return [np.column_stack(v).astype(np.float32) for v in output], models, names
