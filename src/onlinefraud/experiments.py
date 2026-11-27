from __future__ import annotations

import numpy as np
import pandas as pd
from river import compose, drift, linear_model, optim, preprocessing
from sklearn.metrics import roc_auc_score

from onlinefraud.run import (WARMUP, batch_scores, load, online_scores, phase_auc, river_models,
                             windowed_auc)
from onlinefraud.stream import SUDDEN_AT


def logreg(lr: float = 0.02):
    return compose.Pipeline(preprocessing.StandardScaler(),
                            linear_model.LogisticRegression(optimizer=optim.SGD(lr)))


def compare_models(rows, X, y):
    scores = {"frozen_batch": batch_scores(X, y, None), "batch_retrain_10k": batch_scores(X, y, 10_000)}
    speed = {}
    for name, m in river_models().items():
        scores[name], _, speed[name] = online_scores(rows, m)
    return scores, pd.DataFrame([{"model": k, "events_per_sec": round(v)} for k, v in speed.items()])


def recovery(y, scores, keys=("frozen_batch", "batch_retrain_10k", "river_logreg"), step=1_000):
    """AUC in 1k-event windows around the sudden shift."""
    rows = []
    for s in range(SUDDEN_AT - 2 * step, SUDDEN_AT + 12 * step, step):
        rows.append({"events": f"{s // 1000}k-{(s + step) // 1000}k",
                     **{k: round(roc_auc_score(y[s:s + step], scores[k][s:s + step]), 3) for k in keys}})
    return pd.DataFrame(rows)


def learning_rates(rows, y):
    """A higher learning rate adapts faster after a shift but is noisier while nothing changes."""
    scores = {f"lr={lr}": online_scores(rows, logreg(lr))[0] for lr in (0.002, 0.02, 0.2)}
    t = phase_auc(y, scores)
    rec = {k: round(roc_auc_score(y[SUDDEN_AT:SUDDEN_AT + 2000], v[SUDDEN_AT:SUDDEN_AT + 2000]), 3)
           for k, v in scores.items()}
    return pd.concat([t, pd.DataFrame([{"phase": "first 2k after sudden shift", **rec}])], ignore_index=True)


def label_delay(rows, y):
    """Fraud labels arrive late (chargebacks). Online learning can only adapt once they do."""
    out = []
    for d in (0, 1_000, 5_000, 20_000):
        p, _, _ = online_scores(rows, logreg(), label_delay=d)
        a = SUDDEN_AT
        out.append({"label_delay_events": d,
                    "auc_40k_45k": round(roc_auc_score(y[a:a + 5000], p[a:a + 5000]), 3),
                    "auc_45k_70k": round(roc_auc_score(y[a + 5000:70_000], p[a + 5000:70_000]), 3),
                    "auc_overall": round(roc_auc_score(y[WARMUP:], p[WARMUP:]), 3)})
    return pd.DataFrame(out)


def drift_alarms():
    """ADWIN on per-event log loss: when does it fire on the shifting stream, and how often on a stream
    where nothing changes?"""
    out = []
    for shift in (True, False):
        rows, X, y = load(shift=shift)
        _, alarms, _ = online_scores(rows, logreg(), detector=drift.ADWIN())
        # the frozen model never adapts, so its loss shows the shift most plainly
        fp = batch_scores(X, y, None)
        det = drift.ADWIN()
        frozen_alarms = []
        for i in range(WARMUP, len(y)):
            pj = min(max(fp[i], 1e-6), 1 - 1e-6)
            det.update(-np.log(pj if y[i] else 1 - pj))
            if det.drift_detected:
                frozen_alarms.append(i)
        out.append({"stream": "with shifts" if shift else "no shift", "online_logreg_alarms": alarms,
                    "frozen_model_alarms": frozen_alarms[:8] + (["..."] if len(frozen_alarms) > 8 else []),
                    "frozen_alarm_count": len(frozen_alarms)})
    return pd.DataFrame(out)
