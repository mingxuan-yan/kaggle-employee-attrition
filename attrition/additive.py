"""Smooth additive corrections in PyTorch, with zero contribution for unknown levels."""

import json

import numpy as np
import pandas as pd
import torch
from torch import nn


def tokens(fit, others):
    arrays = [np.empty((len(d), fit.shape[1]), dtype=np.int64) for d in [fit] + others]
    edges_a = []
    edges_b = []
    edge_weights = []
    penalties = [0.0]
    vocab = {}
    offset = 1
    for j, c in enumerate(fit):
        codes, levels = pd.factorize(fit[c], sort=True, use_na_sentinel=False)
        arrays[0][:, j] = codes + offset
        for d, out in zip(others, arrays[1:]):
            idx = pd.Index(levels).get_indexer(d[c])
            out[:, j] = np.where(idx >= 0, idx + offset, 0)
        counts = np.bincount(codes, minlength=len(levels))
        penalties.extend(np.clip(np.sqrt(100 / (counts + 1)), 1, 10).tolist())
        if pd.api.types.is_numeric_dtype(fit[c]) and len(levels) > 1:
            values = np.asarray(levels, dtype=float)
            gap = np.diff(values)
            valid = np.isfinite(gap) & (gap > 0)
            a = np.arange(offset, offset + len(levels) - 1)[valid]
            b = a + 1
            g = gap[valid]
            weights = np.clip(np.median(g) / g, 0.1, 10)
            if pd.api.types.is_float_dtype(fit[c]):
                whole_changed = (np.floor(values[:-1] + 1e-7) != np.floor(values[1:] + 1e-7))[valid]
                weights *= np.where(whole_changed, 0.15, 1.0)
            edges_a.extend(a.tolist())
            edges_b.extend(b.tolist())
            edge_weights.extend(weights.tolist())
        vocab[c] = {
            "offset": offset,
            "levels": [v.item() if hasattr(v, "item") else v for v in levels],
        }
        offset += len(levels)
    return arrays, {
        "n_tokens": offset,
        "vocab": vocab,
        "edges_a": edges_a,
        "edges_b": edges_b,
        "edge_weights": edge_weights,
        "rare_penalty": penalties,
    }


class ResidualTokenModel(nn.Module):
    def __init__(self, n_tokens, pairs, rank=4):
        super().__init__()
        self.main = nn.Embedding(n_tokens, 1, padding_idx=0)
        nn.init.zeros_(self.main.weight)
        self.bias = nn.Parameter(torch.zeros(()))
        self.pairs = pairs
        if pairs:
            self.latent = nn.Embedding(n_tokens, rank, padding_idx=0)
            nn.init.normal_(self.latent.weight, std=0.02)
            with torch.no_grad():
                self.latent.weight[0].zero_()
            self.gates = nn.Parameter(torch.ones(len(pairs)))
            self.register_buffer("pair_a", torch.tensor([p[0] for p in pairs], dtype=torch.long))
            self.register_buffer("pair_b", torch.tensor([p[1] for p in pairs], dtype=torch.long))

    def forward(self, x, margin):
        z = margin + self.bias + self.main(x).sum(dim=(1, 2))
        if self.pairs:
            v = self.latent(x)
            z = z + ((v[:, self.pair_a] * v[:, self.pair_b]).sum(dim=-1) * self.gates).sum(dim=-1)
        return z


def fit_model(X, y, margin, meta, pairs, epochs=16, batch=8192, seed=42, threads=4, verbose=True):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = ResidualTokenModel(meta["n_tokens"], pairs, rank=4)
    X = torch.from_numpy(np.asarray(X, dtype=np.int64))
    y = torch.from_numpy(np.asarray(y, dtype=np.float32))
    margin = torch.from_numpy(np.asarray(margin, dtype=np.float32))
    ea = torch.tensor(meta["edges_a"], dtype=torch.long)
    eb = torch.tensor(meta["edges_b"], dtype=torch.long)
    ew = torch.tensor(meta["edge_weights"], dtype=torch.float32)
    rare = torch.tensor(meta["rare_penalty"], dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0005)
    average = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    n_average = 0
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        permutation = torch.randperm(len(y), generator=generator)
        total = 0.0
        for idx in permutation.split(batch):
            opt.zero_grad(set_to_none=True)
            logits = model(X[idx], margin[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y[idx])
            w = model.main.weight[:, 0]
            penalty = 0.01 * (rare * w.square()).mean()
            if len(ea):
                penalty = penalty + 0.05 * (ew * (w[ea] - w[eb]).square()).mean()
            if pairs:
                v = model.latent.weight
                penalty = (
                    penalty
                    + 0.005 * (rare[:, None] * v.square()).mean()
                    + 0.00001 * model.gates.square().mean()
                )
                if len(ea):
                    penalty = penalty + 0.01 * (ew[:, None] * (v[ea] - v[eb]).square()).mean()
            (loss + penalty).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
        scheduler.step()
        if epoch >= max(0, epochs - 4):
            with torch.no_grad():
                for name, p in model.named_parameters():
                    average[name].add_(p)
            n_average += 1
        if verbose and (epoch == 0 or (epoch + 1) % 4 == 0 or epoch == epochs - 1):
            print(
                json.dumps(
                    {"epoch": epoch + 1, "fit_log_loss": total / len(y), "pair_count": len(pairs)}
                ),
                flush=True,
            )
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(average[name] / n_average)
    return model


def predict(model, X, margin, batch=32768):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = torch.from_numpy(np.asarray(X[i : i + batch], dtype=np.int64))
            m = torch.from_numpy(np.asarray(margin[i : i + batch], dtype=np.float32))
            out.append(torch.sigmoid(model(x, m)).numpy())
    return np.concatenate(out)
