"""Fold-local quantization, cross-fitted target statistics and interaction screening."""

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.model_selection import KFold, train_test_split

from .data import make_linear_model


def raw_matrices(fit, others, cats):
    matrices = [np.empty((len(d), fit.shape[1]), dtype=np.float32) for d in [fit] + others]
    cat_indices = []
    for j, c in enumerate(fit):
        if c in cats:
            levels = pd.Index(fit[c].unique())
            cat_indices.append(j)
            for d, out in zip([fit] + others, matrices):
                codes = levels.get_indexer(d[c]).astype(np.float32)
                codes[codes < 0] = np.nan
                out[:, j] = codes
        else:
            for d, out in zip([fit] + others, matrices):
                out[:, j] = d[c].to_numpy(dtype=np.float32)
    return matrices, list(fit.columns), cat_indices


def coarse_codes(fit, others, cats, bins=16):
    matrices = [np.zeros((len(d), fit.shape[1]), dtype=np.int32) for d in [fit] + others]
    cards = []
    for j, c in enumerate(fit):
        if c in cats:
            levels = pd.Index(fit[c].unique())
            for d, out in zip([fit] + others, matrices):
                code = levels.get_indexer(d[c])
                out[:, j] = np.where(code >= 0, code, len(levels))
            cards.append(len(levels) + 1)
        else:
            vals = fit[c].to_numpy(dtype=float)
            finite = vals[np.isfinite(vals)]
            edges = (
                np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1)[1:-1]))
                if len(finite)
                else np.array([])
            )
            for d, out in zip([fit] + others, matrices):
                values = d[c].to_numpy(dtype=float)
                out[:, j] = np.where(
                    np.isfinite(values),
                    np.searchsorted(edges, values, side="right"),
                    len(edges) + 1,
                )
            cards.append(len(edges) + 2)
    return matrices, cards


def digits(fit, others, cats):
    columns = [c for c in fit if c not in cats and pd.api.types.is_float_dtype(fit[c])]
    outputs = []
    for d in [fit] + others:
        parts = []
        for c in columns:
            x = d[c].to_numpy(dtype=float)
            tenth = np.rint(x * 10)
            parts.extend([np.floor(tenth / 10), np.mod(tenth, 10)])
        outputs.append(
            np.column_stack(parts).astype(np.float32)
            if parts
            else np.empty((len(d), 0), np.float32)
        )
    names = [f"{c}__{kind}" for c in columns for kind in ["whole", "tenth"]]
    return outputs, names


def hierarchical_values(
    fit, labels, others, cats, seed, inner_folds=5, coarse_strength=50.0, fine_strength=40.0
):
    """Shrink exact-value rates toward a coarse-bin rate fitted on the same rows.

    Inner KFold is independent of y, so changing a held-out row's label cannot
    affect that row's encoding, including its prior, binning, and count feature.
    """
    y = np.asarray(labels, dtype=float)
    splits = list(KFold(inner_folds, shuffle=True, random_state=seed).split(np.zeros(len(y))))
    coarse, cards = coarse_codes(fit, others, cats, bins=16)
    columns = [(j, c) for j, c in enumerate(fit) if c not in cats]
    outputs = [np.zeros((len(d), 3 * len(columns)), dtype=np.float32) for d in [fit] + others]
    for out_j, (j, c) in enumerate(columns):
        fine, levels = pd.factorize(fit[c], use_na_sentinel=False)
        other_fine = [pd.Index(levels).get_indexer(d[c]) for d in others]
        n_fine = len(levels)
        fine_bin = np.zeros(n_fine, dtype=np.int32)
        fine_bin[fine] = coarse[0][:, j]

        def stats(rows):
            prior = y[rows].mean()
            nc = np.bincount(coarse[0][rows, j], minlength=cards[j])
            sc = np.bincount(coarse[0][rows, j], weights=y[rows], minlength=cards[j])
            pc = (sc + coarse_strength * prior) / (nc + coarse_strength)
            nf = np.bincount(fine[rows], minlength=n_fine)
            sf = np.bincount(fine[rows], weights=y[rows], minlength=n_fine)
            pf = (sf + fine_strength * pc[fine_bin]) / (nf + fine_strength)
            return pc, pf, nf / len(rows)

        def encode(fine_idx, coarse_idx, stat):
            pc, pf, freq = stat
            known = fine_idx >= 0
            safe = np.maximum(fine_idx, 0)
            coarse_p = pc[coarse_idx]
            prob = np.where(known, pf[safe], coarse_p)
            z = logit(np.clip(prob, 1e-5, 1 - 1e-5))
            zc = logit(np.clip(coarse_p, 1e-5, 1 - 1e-5))
            f = np.where(known, freq[safe], 0.0)
            return np.column_stack([z, z - zc, np.log1p(100000 * f)])

        dest = slice(3 * out_j, 3 * out_j + 3)
        for a, b in splits:
            outputs[0][b, dest] = encode(fine[b], coarse[0][b, j], stats(a))
        full = stats(np.arange(len(y)))
        for k, codes in enumerate(other_fine, start=1):
            outputs[k][:, dest] = encode(codes, coarse[k][:, j], full)
    names = [
        f"{c}__{kind}"
        for _, c in columns
        for kind in ["hier_logit", "fine_offset", "log_frequency"]
    ]
    return outputs, names


def screen_pairs(fit, labels, cats, seed, threads, top_k=10):
    """Screen interactions on an inner holdout, never on an outer scored fold."""
    y = np.asarray(labels, dtype=np.int8)
    a, b = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed, stratify=y)
    linear = make_linear_model("logistic", fit.iloc[a], cats, SimpleNamespace(logistic_c=0.1))
    linear.fit(fit.iloc[a], y[a])
    ra, rb = linear.decision_function(fit.iloc[a]), linear.decision_function(fit.iloc[b])
    mats, _, ci = raw_matrices(fit.iloc[a], [fit.iloc[b]], cats)
    additive = LGBMClassifier(
        n_estimators=800,
        learning_rate=0.08,
        num_leaves=2,
        max_depth=1,
        reg_lambda=5,
        min_child_samples=100,
        n_jobs=threads,
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    additive.fit(mats[0], y[a], init_score=ra, categorical_feature=ci)
    ra += additive.booster_.predict(mats[0], raw_score=True, num_threads=threads)
    rb += additive.booster_.predict(mats[1], raw_score=True, num_threads=threads)
    pa = expit(ra)
    residual = y[a] - pa
    hessian = pa * (1 - pa)
    codes, cards = coarse_codes(fit, [], cats, bins=16)
    codes = codes[0]
    old_loss = np.logaddexp(0, rb) - y[b] * rb
    records = []
    for i, j in combinations(range(fit.shape[1]), 2):
        size = cards[i] * cards[j]
        key = codes[:, i] * cards[j] + codes[:, j]
        count = np.bincount(key[a], minlength=size).reshape(cards[i], cards[j])
        g = np.bincount(key[a], weights=residual, minlength=size).reshape(count.shape)
        h = np.bincount(key[a], weights=hessian, minlength=size).reshape(count.shape)
        weight = np.where(count >= 80, h, 0.0)
        effect = np.where(count >= 80, g / (h + 40.0), 0.0)
        # Remove additive row/column effects so pairs compete on interactions.
        for _ in range(8):
            effect -= np.divide(
                (effect * weight).sum(axis=1),
                weight.sum(axis=1),
                out=np.zeros(cards[i]),
                where=weight.sum(axis=1) > 0,
            )[:, None]
            effect -= np.divide(
                (effect * weight).sum(axis=0),
                weight.sum(axis=0),
                out=np.zeros(cards[j]),
                where=weight.sum(axis=0) > 0,
            )[None, :]
        effect = np.where(weight > 0, np.clip(effect, -1.0, 1.0), 0.0)
        corrected = rb + 0.5 * effect.ravel()[key[b]]
        gain = float(np.mean(old_loss - (np.logaddexp(0, corrected) - y[b] * corrected)))
        records.append(
            {
                "indices": [i, j],
                "features": [fit.columns[i], fit.columns[j]],
                "inner_log_loss_gain": gain,
            }
        )
    records.sort(key=lambda r: -r["inner_log_loss_gain"])
    selected = [r for r in records if r["inner_log_loss_gain"] > 0][:top_k]
    return selected, records


def value_keys(fit, others, cats, selected_pairs):
    frames = [fit] + others
    keys = [[] for _ in frames]
    names = []
    pair_flags = []

    def add(name, values, is_pair=False):
        if len(pd.unique(values[0])) < 2:
            return
        names.append(name)
        pair_flags.append(is_pair)
        for dest, value in zip(keys, values):
            dest.append(np.asarray(value))

    for c in fit:
        add(c + "__exact", [d[c].to_numpy() for d in frames])
        if c in cats:
            continue
        if pd.api.types.is_float_dtype(fit[c]):
            # Integer arithmetic prevents adjacent decimal values being merged.
            ticks = [np.rint(d[c].to_numpy(dtype=float) * 10).astype(np.int64) for d in frames]
            add(c + "__whole", [t // 10 for t in ticks])
            add(c + "__tenth", [t % 10 for t in ticks])
        if c == "monthly_income":
            for step in (10, 100, 1000):
                add(c + f"__chunk{step}", [d[c].to_numpy(dtype=np.int64) // step for d in frames])
    coarse, cards = coarse_codes(fit, others, cats, bins=12)
    for j, c in enumerate(fit):
        if c not in cats and fit[c].nunique() > 20:
            add(c + "__quantile12", [a[:, j] for a in coarse])
    for row in selected_pairs:
        a, b = row["indices"]
        add(
            "pair__" + "__".join(row["features"]),
            [x[:, a] * cards[b] + x[:, b] for x in coarse],
            True,
        )
    return keys, names, pair_flags


def crossfit_keys(keys, y, seed=42, strength=40.0, n_splits=5):
    y = np.asarray(y, dtype=float)
    if not keys[0]:
        return [np.empty((len(y), 0))]
    splits = list(KFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y))))
    output = [np.empty((len(k[0]), 2 * len(k)), dtype=np.float32) for k in keys]
    for j in range(len(keys[0])):
        codes, levels = pd.factorize(keys[0][j], sort=False, use_na_sentinel=False)
        other_codes = [pd.Index(levels).get_indexer(k[j]) for k in keys[1:]]

        def estimate(idx):
            count = np.bincount(codes[idx], minlength=len(levels))
            pos = np.bincount(codes[idx], weights=y[idx], minlength=len(levels))
            prior = float(y[idx].mean())
            prob = (pos + strength * prior) / (count + strength)
            return (
                logit(np.clip(prob, 1e-6, 1 - 1e-6)),
                np.log1p(100000 * count / len(idx)),
                logit(np.clip(prior, 1e-6, 1 - 1e-6)),
            )

        for fit_idx, hold_idx in splits:
            z, freq, _ = estimate(fit_idx)
            output[0][hold_idx, 2 * j] = z[codes[hold_idx]]
            output[0][hold_idx, 2 * j + 1] = freq[codes[hold_idx]]
        z, freq, fallback = estimate(np.arange(len(y)))
        for k, code in enumerate(other_codes, start=1):
            known = code >= 0
            safe = np.maximum(code, 0)
            output[k][:, 2 * j] = np.where(known, z[safe], fallback)
            output[k][:, 2 * j + 1] = np.where(known, freq[safe], 0.0)
    assert all(np.isfinite(a).all() for a in output)
    return output


def build_features(fit, y, others, cats, selected_pairs, seed):
    raw, raw_names, cat_indices = raw_matrices(fit, others, cats)
    ds, digit_names = digits(fit, others, cats)
    keys, key_names, pair_flags = value_keys(fit, others, cats, selected_pairs)
    encoded = crossfit_keys(keys, y, seed=seed)
    encoded_names = [n + "__" + t for n in key_names for t in ("mean_logit", "log_frequency")]
    plain_count = 2 * sum(not p for p in pair_flags)
    matrices = {
        "plain": [np.column_stack([a, b, c[:, :plain_count]]) for a, b, c in zip(raw, ds, encoded)],
        "joint": [np.column_stack([a, b, c]) for a, b, c in zip(raw, ds, encoded)],
    }
    # Native category codes stay in the tree matrix, but not as ordinal GLM inputs.
    linear_indices = {
        k: [j for j in range(m[0].shape[1]) if j not in cat_indices] for k, m in matrices.items()
    }
    metadata = {
        "cat_indices": cat_indices,
        "plain_names": raw_names + digit_names + encoded_names[:plain_count],
        "joint_names": raw_names + digit_names + encoded_names,
        "linear_indices": linear_indices,
        "key_names": key_names,
        "selected_pairs": selected_pairs,
    }
    return matrices, metadata
