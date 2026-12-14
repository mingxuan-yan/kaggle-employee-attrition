"""Command line for reproducible experiments. No network access or automatic submissions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .data import load_data
from .models import SEED, run_fold


class OutOfFold:
    """Require exactly one held-out probability per row before computing pooled AUC."""

    def __init__(self, size):
        self.values = np.full(size, np.nan)

    def add(self, idx, p):
        idx = np.asarray(idx)
        p = np.asarray(p)
        if idx.ndim != 1 or idx.dtype.kind not in "iu" or len(np.unique(idx)) != len(idx):
            raise ValueError("Expected a vector of distinct row positions")
        if (
            np.any(idx < 0)
            or np.any(idx >= len(self.values))
            or np.any(np.isfinite(self.values[idx]))
        ):
            raise ValueError("Invalid or repeated validation rows")
        if p.shape != idx.shape or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
            raise ValueError("Invalid probabilities")
        self.values[idx] = p

    def score(self, y):
        if not np.isfinite(self.values).all():
            raise ValueError("Incomplete validation coverage")
        return float(roc_auc_score(y, self.values))


def example():
    rng = np.random.default_rng(SEED)
    n = 2400
    a = rng.integers(0, 15, n)
    b = np.round(rng.normal(5, 1, n), 1)
    c = rng.choice(["sales", "technical", "admin"], size=n)
    frame = pd.DataFrame(dict(tenure=a, score=b, role=c))
    y = rng.binomial(1, expit(2 - 0.1 * a - 0.6 * b + 0.7 * (c == "sales"))).astype("int8")
    return frame.iloc[:-400], frame.iloc[-400:], y[:-400], ["role"]


def train(x, xt, y, cats, stage, threads, quick):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    coverage = {}
    scores = {}
    selected = "hier" if stage == "ablation" else stage
    test_sum = np.zeros(len(xt))
    for fold, (a, b) in enumerate(splitter.split(x, y)):
        results = run_fold(
            x.iloc[a], y[a], [x.iloc[b], xt], y[b], cats, fold, threads, stage, quick
        )
        for name, pred in results.items():
            if name not in coverage:
                coverage[name] = OutOfFold(len(x))
                scores[name] = {"fold_auc": []}
            coverage[name].add(b, pred["val"])
            scores[name]["fold_auc"].append(float(roc_auc_score(y[b], pred["val"])))
        prob = np.asarray(results[selected]["test"])
        if prob.shape != test_sum.shape or not np.all(
            np.isfinite(prob) & (prob >= 0) & (prob <= 1)
        ):
            raise ValueError("Invalid test predictions")
        test_sum += prob
        print(
            f"Fold {fold + 1}/5 | {selected} AUC {scores[selected]['fold_auc'][-1]:.6f}", flush=True
        )
    for name, oof in coverage.items():
        scores[name]["oof_auc"] = oof.score(y)
        print(f"{name:10s}  pooled OOF AUC {scores[name]['oof_auc']:.8f}")
    return scores, test_sum / 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--positive-label", default="Yes")
    parser.add_argument("--stage", choices=["ablation", "v1", "v4", "v7"], default="ablation")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--output", type=Path, help="Output directory (default runs/<stage>-<mode>)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--demo", action="store_true", help="Offline toy example for the ablation pipeline"
    )
    mode.add_argument(
        "--quick", action="store_true", help="Use a subset and fewer iterations for a smoke test"
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.demo and args.stage != "ablation":
        parser.error("Synthetic demo supports --stage ablation only")
    if args.demo:
        x, xt, y, cats = example()
        mode = "demo"
    else:
        source = ["train.csv", "test.csv", "sample_submission.csv"]
        if not all((args.data / f).is_file() for f in source):
            parser.error(
                "Provide train.csv, test.csv and sample_submission.csv via --data or try --demo"
            )
        train_df, test, sample, x, xt, labels, cats, target, key = load_data(
            args.data, args.positive_label
        )
        del train_df
        y = labels.to_numpy()
        if args.quick:
            x, xt, y = x.iloc[:10000], xt.iloc[:400], y[:10000]
        mode = "quick" if args.quick else "full"
    out = args.output or Path("runs") / f"{args.stage}-{mode}"
    out.mkdir(exist_ok=True, parents=True)
    print(f"{mode} | stage={args.stage} | train={len(x):,} test={len(xt):,}", flush=True)
    scores, pred = train(x, xt, y, cats, args.stage, args.threads, mode != "full")
    metadata = dict(
        mode=mode, stage=args.stage, seed=SEED, train_rows=len(x), test_rows=len(xt), scores=scores
    )
    (out / "metrics.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if mode == "full":
        sample[target] = sample[key].map(pd.Series(pred, index=test[key]))
        sample.to_csv(out / "submission.csv", index=False)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
