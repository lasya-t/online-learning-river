"""python -m onlinefraud"""
import warnings

import pandas as pd

from onlinefraud import experiments as ex
from onlinefraud.run import load, phase_auc

warnings.simplefilter("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 80)


def show(title, df):
    print(f"\n== {title}\n{df.to_string(index=False)}")


def main() -> None:
    rows, X, y = load()
    print(f"events={len(y):,}  fraud rate={y.mean():.2%}  (sudden shift at 40k, gradual 70k-90k)")
    scores, speed = ex.compare_models(rows, X, y)
    show("ROC AUC by phase", phase_auc(y, scores))
    show("throughput", speed)
    show("recovery around the sudden shift (AUC per 1k events)", ex.recovery(y, scores))
    show("online logistic regression: learning rate", ex.learning_rates(rows, y))
    show("online logistic regression: labels arriving late", ex.label_delay(rows, y))
    show("ADWIN drift alarms (event index)", ex.drift_alarms())


if __name__ == "__main__":
    main()
