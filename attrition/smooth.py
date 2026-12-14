"""Piecewise numeric features and a small neural correction to the GLM."""

import math

import numpy as np
import pandas as pd
import torch
from torch import nn


def prep(frame):
    state = {}
    for c in frame:
        x = frame[c]
        if not pd.api.types.is_numeric_dtype(x) or x.nunique() <= 9:
            state[c] = ("cat", pd.Index(x.unique()))
        else:
            vals = x.to_numpy(dtype=float)
            knots = np.unique(np.quantile(vals, [0.02, 0.15, 0.35, 0.55, 0.75, 0.90, 0.98]))
            state[c] = ("num", vals.mean(), max(1e-7, vals.std()), knots)
    return state


def transform(frame, state):
    parts = []
    for c, s in state.items():
        if s[0] == "cat":
            code = s[1].get_indexer(frame[c])
            eye = np.eye(len(s[1]), dtype=np.float32)
            parts.append(np.vstack([eye, np.zeros((1, len(eye)), np.float32)])[code])
        else:
            x = frame[c].to_numpy(dtype=np.float32)
            knots = s[3].astype(np.float32)
            parts.append(np.clip((x - s[1]) / s[2], -4, 4).astype(np.float32)[:, None])
            if len(knots) > 1:
                ramps = (x[:, None] - knots[:-1]) / np.diff(knots)
                parts.append(np.clip(ramps, 0.0, 1.0) - 0.5)
    X = np.ascontiguousarray(np.column_stack(parts), dtype=np.float32)
    assert np.isfinite(X).all()
    return X


def make_net(n):
    model = nn.Sequential(
        nn.Linear(n, 64),
        nn.SiLU(),
        nn.Dropout(0.25),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Dropout(0.20),
        nn.Linear(32, 1),
    )
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def inference(n, state):
    with torch.random.fork_rng(devices=[]):
        out = make_net(n)
    out.load_state_dict(state)
    return out.double().eval()


@torch.inference_mode()
def infer(model, arr):
    return np.concatenate(
        [
            model(torch.from_numpy(a).double()).flatten().numpy()
            for a in np.array_split(arr, max(1, math.ceil(len(arr) / 16384)))
        ]
    )


def train_epochs(x, m, y, seed, epochs):
    torch.manual_seed(seed)
    model = make_net(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.05)
    gen = torch.Generator().manual_seed(seed + 1701)
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(1, max(epochs) + 1):
        lr = 0.0002 + 0.0028 * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / 15))
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        for rows in torch.randperm(len(y), generator=gen).split(4096):
            opt.zero_grad(set_to_none=True)
            value = loss_fn(m[rows] + model(x[rows]).squeeze(1), y[rows])
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        if epoch in epochs:
            yield epoch, model
