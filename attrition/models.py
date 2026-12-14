"""Rebuild the selected path, without machine-specific caches or tuning controllers."""

from types import SimpleNamespace

import numpy as np
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from . import data, features

SEED = 20261206
KEYS = ("val", "test")


def odds(p):
    return logit(np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7))


def blocks(x):
    return dict(zip(("fit", "val", "test"), x, strict=True))


def blend(a, b, w):
    return {s: expit((1 - w) * odds(a[s]) + w * odds(b[s])) for s in KEYS}


def trees(x, margin, y, categorical, fold, threads, counts, *, rich=False):
    """Fit once and recover intermediate checkpoints. Restore the separate GLM offset."""
    model = LGBMClassifier(
        n_estimators=max(counts),
        learning_rate=0.04 if rich else 0.08,
        num_leaves=4,
        max_depth=2,
        min_child_samples=100 if rich else 80,
        reg_lambda=10 if rich else 5,
        subsample=0.9 if rich else 0.85,
        subsample_freq=1,
        colsample_bytree=0.8 if rich else 0.95,
        max_bin=255,
        cat_smooth=50,
        cat_l2=10,
        min_data_per_group=100,
        n_jobs=threads,
        random_state=SEED + fold,
        verbosity=-1,
        force_col_wise=True,
        deterministic=True,
        metric="auc",
    )
    model.fit(x["fit"], y, init_score=margin["fit"], categorical_feature=categorical)
    return {
        n: {
            s: expit(
                margin[s]
                + model.booster_.predict(x[s], raw_score=True, num_iteration=n, num_threads=threads)
            )
            for s in KEYS
        }
        for n in counts
    }


def xgb_checkpoints(x, margin, y, catidx, columns, fold, threads, counts):
    import xgboost as xgb

    types = ["c" if j in catidx else "q" for j in range(len(columns))]
    dm = {
        k: xgb.DMatrix(
            m,
            label=y if k == "fit" else None,
            base_margin=margin[k],
            feature_names=columns,
            feature_types=types,
            enable_categorical=True,
            nthread=threads,
        )
        for k, m in x.items()
    }
    params = dict(
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        max_depth=3,
        eta=0.04,
        min_child_weight=30,
        reg_lambda=20,
        reg_alpha=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        max_bin=256,
        nthread=threads,
        seed=SEED + fold,
    )
    model = xgb.train(params, dm["fit"], num_boost_round=max(counts), verbose_eval=False)
    return {n: {k: model.predict(dm[k], iteration_range=(0, n)) for k in KEYS} for n in counts}


def first_stage(fit, y, others, cats, fold, threads, stage, quick):
    glm = data.make_linear_model("logistic", fit, cats, SimpleNamespace(logistic_c=0.1))
    glm.fit(fit, y)
    margin = blocks([glm.decision_function(d) for d in [fit, *others]])
    raw, cols, ci = features.raw_matrices(fit, others, cats)
    dig, dnames = features.digits(fit, others, cats)
    hier, hnames = features.hierarchical_values(fit, y, others, cats, SEED + fold + 311)
    n, ln, xn = (16, 10, 12) if quick else (2000, 1200, 1600)
    results = {}
    for name, groups in [("raw", [raw]), ("digits", [raw, dig]), ("hier", [raw, dig, hier])]:
        x = blocks([np.column_stack(v) for v in zip(*groups, strict=True)])
        counts = [n, ln] if stage != "ablation" and name == "hier" else [n]
        checkpoints = trees(x, margin, y, ci, fold, threads, counts)
        results[name] = checkpoints[n]
    if stage == "ablation":
        return results, margin
    from . import additive

    xg = xgb_checkpoints(x, margin, y, ci, cols + dnames + hnames, fold, threads, [n, xn])
    results["xgb"] = xg[n]
    del x
    tok, meta = additive.tokens(fit, others)
    net = additive.fit_model(
        tok[0],
        y,
        margin["fit"],
        meta,
        [],
        epochs=4 if quick else 16,
        threads=min(3, threads),
        seed=SEED + fold,
        verbose=False,
    )
    results["additive"] = {
        k: additive.predict(net, tok[i], margin[k]) for i, k in enumerate(KEYS, 1)
    }
    components = [(checkpoints[ln], 0.45), (xg[xn], 0.45), (results["additive"], 0.10)]
    results["v1"] = {
        k: expit(sum(w * logit(np.clip(p[k], 1e-8, 1 - 1e-8)) for p, w in components)) for k in KEYS
    }
    return results, margin


def polynomial_model(fit, y, others, cats, pairs, rich):
    from . import polynomial as poly

    meta = poly.basis_metadata(fit, cats, pairs)
    m = poly.design(fit, meta, normalize=False)
    meta["center"] = m.mean(axis=0)
    meta["scale"] = np.maximum(np.array([m[:, j].std() for j in range(m.shape[1])]), 1e-6)
    m -= meta["center"]
    m /= meta["scale"]
    coef, _ = poly.fit(m, y.astype(float), rich["fit"], 1000.0)
    return {k: poly.predict(d, rich[k], meta, coef) for d, k in zip(others, KEYS)}


def advanced_bases(fit, y, others, cats, fold, threads, results, raw, stage, quick):
    from . import conditional, gam
    from . import coordinates as co

    pairs, _ = features.screen_pairs(fit, y, cats, SEED + fold + 911, threads, top_k=10)
    matrices, meta = features.build_features(fit, y, others, cats, pairs, SEED + fold + 1701)
    joint = blocks(matrices["joint"])
    del matrices
    rich, _ = co.encoded_offset(joint, raw, meta["linear_indices"]["joint"], y)
    counts = [6, 9, 12] if quick else [1000, 1600, 2400]
    if stage == "v7":
        joint_trees = trees(joint, rich, y, meta["cat_indices"], fold, threads, counts, rich=True)
    extras, _, _ = co.residual_coordinates(fit, others)
    for k, extra in zip(joint, extras):
        joint[k] = np.column_stack([joint[k], extra])
    oblique = trees(
        joint, rich, y, meta["cat_indices"], fold, min(threads, 4), [counts[-1]], rich=True
    )[counts[-1]]
    del joint, extras
    results["v2"] = blend(results["v1"], oblique, 0.50)
    polynomial = polynomial_model(fit, y, others, cats, pairs, rich)
    results["v3"] = blend(results["v2"], polynomial, 0.25)
    enc, _, state = conditional.crossfit_residual_features(
        fit, y, others, cats, seed=20261208 + fold + 1701, ridge=20.0
    )
    cond, _ = conditional.corrected_offset(enc, rich, y)
    del enc, state
    results["v4"] = {k: expit(odds(results["v3"][k]) + 0.5 * (cond[k] - rich[k])) for k in KEYS}
    if stage == "v4":
        return None
    matrices, meta = gam.design(fit, others, cats, pairs)
    coef, _ = gam.fit_model(
        matrices[0],
        y,
        raw["fit"],
        meta,
        dict(ridge=20.0, smooth=50.0, pair_ridge=300.0),
        verbose=False,
    )
    pair_gam = {
        k: expit(raw[k] + matrices[i] @ coef[:-1] + coef[-1]) for i, k in enumerate(KEYS, 1)
    }
    members = [results[m] for m in ("additive", "raw", "digits", "hier", "xgb")]
    members.extend([pair_gam, oblique, *joint_trees.values(), polynomial])
    return members, rich, cond


def stack_correction(prior, members, margins, parts, labels):
    from . import stack

    def matrix(k):
        b = odds(prior[k])
        columns = [odds(p[k]) for p in members] + [m[k] for m in margins]
        return np.column_stack([b] + [col - b for col in columns] + [np.ones(len(b))])

    x = matrix("val")
    delta = np.full(len(labels), np.nan)
    for a, b in parts:
        delta[b] = stack.correct(x[b], stack.fit(x[a], labels[a], 15))
    return dict(val=delta, test=stack.correct(matrix("test"), stack.fit(x, labels, 15)))


def neural_offset(fit, y, others, margin, fold, threads, quick):
    import torch

    from . import smooth

    torch.set_num_threads(min(3, threads))
    state = smooth.prep(fit)
    x = torch.from_numpy(smooth.transform(fit, state))
    target = torch.tensor(y, dtype=torch.float32)
    offset = torch.tensor(margin["fit"], dtype=torch.float32)
    features_out = [smooth.transform(d, state) for d in others]
    seeds = [61214] if quick else [61214, 41281, 91713]
    out = {k: margin[k].copy() for k in KEYS}
    for seed in seeds:
        for _, model in smooth.train_epochs(x, offset, target, seed + fold, [2 if quick else 16]):
            net = smooth.inference(x.shape[1], model.state_dict())
            for k, values in zip(KEYS, features_out):
                out[k] += smooth.infer(net, values) / len(seeds)
    return out


def add_v7(fit, y, others, labels, fold, threads, results, raw, bases, quick):
    """Only the two cross-fitted heads may access the outer fold's targets."""
    from . import context, update

    members, rich, cond = bases
    parts = list(KFold(5, shuffle=True, random_state=17041 + fold).split(labels))
    prior = results["v4"]
    changes = stack_correction(prior, members, [raw, rich, cond], parts, labels)
    results["stack"] = {k: expit(odds(prior[k]) + 0.5 * changes[k]) for k in KEYS}
    c = context.fit(fit, cond["fit"], y)
    results["context"] = {
        k: expit(
            odds(results["stack"][k]) + 0.03 * context.predict(c, d, cond[k], [300])["joint_300"]
        )
        for k, d in zip(KEYS, others)
    }
    nn = neural_offset(fit, y, others, cond, fold, threads, quick)
    results["smooth"] = {k: expit(0.85 * odds(results["context"][k]) + 0.15 * nn[k]) for k in KEYS}
    state = update.coding(fit, np.arange(len(fit)), 12)
    val, test = [update.encode(d, state) for d in others]
    delta, _ = update.fit(val, test, prior["val"], labels, state, parts, 600, "exact")
    results["v7"] = {k: expit(odds(results["smooth"][k]) + 0.25 * delta[k]) for k in KEYS}


def run_fold(fit, y, others, labels, cats, fold, threads, stage, quick=False):
    with threadpool_limits(limits=threads):
        results, raw = first_stage(fit, y, others, cats, fold, threads, stage, quick)
        if stage in ("v4", "v7"):
            bases = advanced_bases(fit, y, others, cats, fold, threads, results, raw, stage, quick)
        if stage == "v7":
            add_v7(fit, y, others, labels, fold, threads, results, raw, bases, quick)
    return results
