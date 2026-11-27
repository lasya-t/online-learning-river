"""A stream of card-not-present orders whose fraud pattern changes twice, at known points.

0 – 40k     fraud = big orders from young accounts, often with a shipping/billing country mismatch
40k         sudden change: a ring switches to small orders on brand-new devices at night
70k – 90k   gradual change: the old big-order pattern fades back in as the ring winds down
"""
from __future__ import annotations

import numpy as np

N = 100_000
SUDDEN_AT = 40_000
GRADUAL = (70_000, 90_000)
FEATURES = ["amount", "account_age_days", "new_device", "country_mismatch", "night", "items"]


def _size(x):
    return np.log1p(x["amount"]) / np.log1p(400)  # about 1.0 for a $400 order


def _score_old(x):
    return -4.2 + 3.2 * _size(x) - 0.012 * x["account_age_days"] + 1.4 * x["country_mismatch"]


def _score_new(x):
    return -4.0 + 2.6 * x["new_device"] + 1.8 * x["night"] - 1.8 * _size(x) + 0.3 * x["items"]


def regime_weight(i: int) -> float:
    """How much of the *new* pattern is in force at event i (0 = old pattern, 1 = new)."""
    if i < SUDDEN_AT:
        return 0.0
    if i < GRADUAL[0]:
        return 1.0
    if i < GRADUAL[1]:
        return 1.0 - (i - GRADUAL[0]) / (GRADUAL[1] - GRADUAL[0])
    return 0.0


def events(n: int = N, seed: int = 11, shift: bool = True):
    """Yields (i, features dict, is_fraud). For each event the pattern in force is drawn by regime_weight.
    With shift=False the old pattern holds throughout (used to count false drift alarms)."""
    rng = np.random.default_rng(seed)
    for i in range(n):
        x = {"amount": float(np.round(rng.lognormal(3.8, 0.9), 2)),
             "account_age_days": float(rng.exponential(200)),
             "new_device": float(rng.random() < 0.15),
             "country_mismatch": float(rng.random() < 0.08),
             "night": float(rng.random() < 0.2),
             "items": float(rng.integers(1, 6))}
        new = rng.random() < (regime_weight(i) if shift else 0.0)
        z = _score_new(x) if new else _score_old(x)
        y = bool(rng.random() < 1 / (1 + np.exp(-z)))
        yield i, x, y
