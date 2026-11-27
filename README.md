# online-learning-river

When does a model that learns from every event beat one trained in batches? A comparison on an order-fraud
stream whose pattern changes at known points, using [river](https://riverml.xyz) for the online models and
scikit-learn for the batch ones.

## The stream

100,000 card-not-present orders, 5.1% fraud, simulated so the truth is known:

- **0–40k:** fraud is big orders from young accounts, often with a shipping/billing country mismatch.
- **40k, sudden shift:** a ring switches to small orders on brand-new devices at night.
- **70k–90k, gradual shift:** the old pattern fades back in as the ring winds down.

Every model is scored on an event *before* it may learn from it (test-then-train), so the numbers are
honest out-of-sample. Nothing is scored in the first 10k events; the frozen batch model trains on them.

## Results

`python -m onlinefraud` (with `PYTHONPATH=src`). ROC AUC by phase:

| phase | frozen batch LR | batch LR retrained every 10k | river LR | Hoeffding adaptive tree | adaptive random forest |
|---|---|---|---|---|---|
| stable (10k–40k) | **0.807** | **0.807** | 0.798 | 0.783 | 0.706 |
| after sudden shift (40k–70k) | 0.498 | 0.717 | **0.829** | 0.757 | 0.802 |
| gradual shift (70k–90k) | 0.633 | 0.725 | **0.763** | 0.724 | 0.728 |
| settled again (90k–100k) | **0.819** | 0.773 | 0.807 | 0.645 | 0.723 |

- **While nothing changes, batch wins slightly.** The online model is 0.01 lower, the price of learning one
  noisy step at a time.
- **After the sudden shift the frozen model is a coin toss** (0.498) for as long as it runs. Retraining every
  10k events recovers, but only at the next retrain: in 1k-event windows its AUC sits at 0.45–0.50 from 40k
  to 50k, then jumps to 0.83. The online model is at 0.63 in the first 1k events after the shift and 0.82
  by the second.
- **The frozen model is best at the very end,** because the pattern it learned came back. The models that
  adapted had to unlearn the ring's pattern. Adapting is not free.
- **Simple beats fancy here.** The online logistic regression beats both river tree models and runs at about
  94k events/s, against 29k for the forest and 13k for the Hoeffding tree. The fraud signal is close to
  linear in these features, which favours it; with interactions the trees would have a better chance.

### Learning rate (online LR)

| phase | lr 0.002 | lr 0.02 | lr 0.2 |
|---|---|---|---|
| stable | 0.792 | **0.798** | 0.749 |
| first 2k events after the shift | 0.558 | 0.739 | **0.803** |
| after sudden shift (40k–70k) | 0.801 | **0.829** | 0.806 |
| settled again | 0.759 | **0.807** | 0.744 |

The trade-off you'd expect: a high rate recovers fastest but is noisy the rest of the time, and a low one
is too slow to follow the shift. 0.02 was best over the whole stream.

### Labels that arrive late

Fraud labels come from chargebacks, often weeks later. With the label of event *i* only arriving at event
*i + delay*:

| label delay (events) | AUC 40k–45k | AUC 45k–70k | overall |
|---|---|---|---|
| 0 | 0.806 | 0.833 | 0.806 |
| 1,000 | 0.724 | 0.832 | 0.799 |
| 5,000 | 0.485 | 0.821 | 0.770 |
| 20,000 | 0.443 | 0.619 | 0.602 |

**Online learning can't adapt faster than the labels arrive.** With a 5k delay it is as blind as the frozen
model for the first 5k events after the shift. At 20k its overall AUC (0.602) falls below even the frozen
model's (0.641; batch retraining every 10k gets 0.747), because it is always learning a pattern from 20k
events ago. If labels are
slow, the speed of learning matters much less than the speed of labels.

### Drift alarms (ADWIN on per-event log loss)

| stream | online LR alarms | frozen model alarms |
|---|---|---|
| with shifts | 40,303 · 93,295 | 40,111 · 78,255 · 89,583 |
| no shift (same seed, old pattern throughout) | none | none |

ADWIN caught the sudden shift within 111–303 events and raised no false alarms on the stable stream. On
the online model it barely notices the gradual phase, because the model keeps adapting; on the frozen model
it fires twice during it. An alarm from a frozen model is a good trigger to retrain.

## Layout

```
src/onlinefraud/stream.py        the simulated stream and its shift points
src/onlinefraud/run.py           test-then-train loop, batch scoring, AUC by window and phase
src/onlinefraud/experiments.py   the comparisons above
tests/                           pytest
```

## Run

```
pip install -r requirements.txt
PYTHONPATH=src python -m onlinefraud     # about a minute
pytest -q
```

## Limits

One synthetic stream with one seed. The models use default settings apart from the learning-rate test,
and the tree models were not tuned. Real fraud also adapts to the model, which a fixed simulated shift does
not capture.
