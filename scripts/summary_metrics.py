"""Per-class results of the current model (v2 rule) and the two modes of the final model, from notebook 07.

Per drug profile, mean over the 15 outer strict folds.

    python scripts/summary_metrics.py        -> results/13_final_metrics.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, precision_recall_fscore_support,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
import nested as N      # noqa: E402


def main():
    oof = pd.read_csv(RES / "07_nested_oof.csv.gz")
    choices = pd.read_csv(RES / "07_nested_choices.csv").set_index(["seed", "fold"])
    results = {}
    for (seed, fold), g in oof.groupby(["seed", "fold"]):
        y, w = g["label"].values, g["w_prof"].values
        old = g[["old_MILD", "old_MODERATE", "old_CRITICAL"]].values
        cal = g[["cal_MILD", "cal_MODERATE", "cal_CRITICAL"]].values
        threshold = choices.loc[(seed, fold), "threshold 0.80"]
        for name, p, pred in (("before (uncalibrated)", old, old.argmax(1)), ("balanced mode", cal, cal.argmax(1)),
                              ("screening mode", cal, N.decide(cal, threshold))):
            P, R, F, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], sample_weight=w, zero_division=0)
            row = {"accuracy": accuracy_score(y, pred, sample_weight=w), "macro-F1": F.mean()}
            for i, c in enumerate(["Mild", "Moderate", "Critical"]):
                row.update({f"{c} precision": P[i], f"{c} recall": R[i], f"{c} F1": F[i]})
            row["Critical PR-AUC"] = average_precision_score(y == 2, p[:, 2], sample_weight=w)
            row["Critical ROC-AUC"] = roc_auc_score(y == 2, p[:, 2], sample_weight=w)
            results.setdefault(name, []).append(row)
    table = pd.DataFrame({k: pd.DataFrame(v).mean() for k, v in results.items()}).round(3)
    table.index.name = "measure"
    table.to_csv(RES / "13_final_metrics.csv")
    print(table.to_string())


if __name__ == "__main__":
    main()
