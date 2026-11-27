"""Test-then-train over the stream: every model scores an event before it may learn from it."""
from __future__ import annotations

import time
from collections import deque

import numpy as np
import pandas as pd
from river import compose, drift, forest, linear_model, optim, preprocessing, tree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from onlinefraud.stream import FEATURES, GRADUAL, N, SUDDEN_AT, events

WARMUP = 10_000   # nobody is scored before this; the frozen batch model trains on it
WINDOW = 5_000    # AUC is reported per window


def river_models() -> dict:
    return {
        "river_logreg": compose.Pipeline(preprocessing.StandardScaler(),
                                         linear_model.LogisticRegression(optimizer=optim.SGD(0.02))),
        "river_hoeffding_adaptive": tree.HoeffdingAdaptiveTreeClassifier(seed=1),
        "river_adaptive_forest": forest.ARFClassifier(n_models=5, seed=1),
    }


def load(n: int = N, seed: int = 11, shift: bool = True):
    rows = list(events(n, seed, shift))
    X = np.array([[x[f] for f in FEATURES] for _, x, _ in rows])
    y = np.array([yy for *_, yy in rows])
    return rows, X, y


def batch_scores(X, y, retrain_every: int | None) -> np.ndarray:
    """Logistic regression trained on the first WARMUP events; optionally retrained on the latest WARMUP
    labelled events every `retrain_every` events."""
    p = np.full(len(y), np.nan)
    start = WARMUP
    model = LogisticRegression(max_iter=1000).fit(X[:WARMUP], y[:WARMUP])
    while start < len(y):
        end = len(y) if retrain_every is None else min(start + retrain_every, len(y))
        p[start:end] = model.predict_proba(X[start:end])[:, 1]
        if retrain_every is not None:
            model = LogisticRegression(max_iter=1000).fit(X[end - WARMUP:end], y[end - WARMUP:end])
        start = end
    return p


def online_scores(rows, model, label_delay: int = 0, detector=None):
    """Score each event, then learn from the event whose label has arrived `label_delay` events later."""
    p = np.full(len(rows), np.nan)
    pending: deque = deque()
    alarms = []
    t0 = time.perf_counter()
    for i, x, y in rows:
        if i >= WARMUP:
            p[i] = model.predict_proba_one(x).get(True, 0.0)
        pending.append((i, x, y))
        while pending and pending[0][0] <= i - label_delay:
            j, xj, yj = pending.popleft()
            if detector is not None and j >= WARMUP:
                # watch the model's log loss on each labelled event
                pj = min(max(p[j], 1e-6), 1 - 1e-6)
                detector.update(-np.log(pj if yj else 1 - pj))
                if detector.drift_detected:
                    alarms.append(j)
            model.learn_one(xj, yj)
    return p, alarms, len(rows) / (time.perf_counter() - t0)


def windowed_auc(y, scores: dict) -> pd.DataFrame:
    out = []
    for s in range(WARMUP, len(y), WINDOW):
        sl = slice(s, s + WINDOW)
        out.append({"from": s, **{k: round(roc_auc_score(y[sl], v[sl]), 3) for k, v in scores.items()}})
    return pd.DataFrame(out)


PHASES = {"stable (10k-40k)": (WARMUP, SUDDEN_AT), "after sudden shift (40k-70k)": (SUDDEN_AT, GRADUAL[0]),
          "gradual shift (70k-90k)": GRADUAL, "settled again (90k-100k)": (GRADUAL[1], N)}


def phase_auc(y, scores: dict) -> pd.DataFrame:
    rows = []
    for name, (a, b) in PHASES.items():
        rows.append({"phase": name, **{k: round(roc_auc_score(y[a:b], v[a:b]), 3) for k, v in scores.items()}})
    return pd.DataFrame(rows)
