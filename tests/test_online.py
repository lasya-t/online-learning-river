import warnings

import numpy as np
import pytest
from river import drift

from onlinefraud.experiments import logreg
from onlinefraud.run import WARMUP, batch_scores, load, online_scores
from onlinefraud.stream import regime_weight

warnings.simplefilter("ignore")


@pytest.fixture(scope="module")
def stream():
    return load(n=50_000)


def test_regime_weight_marks_the_shifts():
    assert regime_weight(39_999) == 0 and regime_weight(40_000) == 1
    assert regime_weight(80_000) == pytest.approx(0.5)
    assert regime_weight(95_000) == 0


def test_no_model_sees_a_label_before_scoring_it(stream):
    rows, _, y = stream
    model = logreg()
    p, _, _ = online_scores(rows[:WARMUP + 200], model)
    assert np.isnan(p[:WARMUP]).all() and not np.isnan(p[WARMUP:WARMUP + 200]).any()


def test_label_delay_holds_back_learning(stream):
    rows, *_ = stream
    seen = []

    class Spy:
        def predict_proba_one(self, x):
            return {True: 0.5}

        def learn_one(self, x, y):
            seen.append(x)

    online_scores(rows[:3000], Spy(), label_delay=1000)
    assert len(seen) == 2000  # by event 2999 only events 0..1999 have their labels


def test_frozen_model_collapses_and_online_recovers(stream):
    from sklearn.metrics import roc_auc_score
    rows, X, y = stream
    frozen = batch_scores(X, y, None)
    online, _, _ = online_scores(rows, logreg())
    after = slice(42_000, 50_000)
    assert roc_auc_score(y[after], frozen[after]) < 0.6
    assert roc_auc_score(y[after], online[after]) > 0.78


def test_adwin_fires_soon_after_the_shift(stream):
    rows, *_ = stream
    _, alarms, _ = online_scores(rows, logreg(), detector=drift.ADWIN())
    assert alarms and 40_000 <= alarms[0] < 41_000
