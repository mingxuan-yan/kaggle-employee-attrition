"""Regularized logistic stacking around fixed reference logits."""

import numpy as np
from scipy.special import expit


def fit(X, y, ridge):
    # Prior logit is fixed baseline, with unpenalized intercept. Deviations
    # get L2 regularization in logit space with the same penalty per row.
    n, p = X.shape
    coefficient = np.zeros(p)
    penalty = np.full(p, ridge * n / 100000.0)
    penalty[-1] = 0.0
    for step in range(20):
        p0 = expit(X[:, 0] + X @ coefficient)
        g = X.T @ (p0 - y) + penalty * coefficient
        if np.max(np.abs(g)) / n < 1.0e-10:
            break
        h = X.T @ (X * (p0 * (1 - p0))[:, None]) + np.diag(penalty)
        coefficient -= np.linalg.solve(h, g)
    assert np.max(np.abs(g)) / n < 1.0e-8 and 1 + coefficient[0] > 0.2
    return coefficient


def correct(X, coefficient):
    return X[:, 1:-1] @ (coefficient[1:-1] / (1 + coefficient[0]))
