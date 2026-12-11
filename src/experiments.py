"""Compare an experiment with the step-2 baseline, fold by fold (both produced by nested.run on the same folds).

Judged as fixed in ISSUES_AND_PLAN.md: Critical precision at recall 0.80 and Critical PR-AUC.
  - "precision at recall 0.80" is read from each outer fold's precision-recall curve, so both models are compared at
    exactly the same recall. It is a comparison measure, not an operating point.
  - "nested operating point" is what deployment would give: the threshold chosen in the inner folds (target 0.80).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

PROB = "cal_CRITICAL"


def per_fold(oof, rows):
    """One row per outer fold: PR-AUC, precision at recall 0.80, and the nested operating point."""
    out = []
    for (seed, fold), g in oof.groupby(["seed", "fold"]):
        y, p, w = (g["label"] == 2).values, g[PROB].values, g["w_prof"].values
        precision, recall, _ = precision_recall_curve(y, p, sample_weight=w)
        out.append({"seed": seed, "fold": fold,
                    "PR-AUC": average_precision_score(y, p, sample_weight=w),
                    "precision at recall 0.80": precision[recall >= 0.80].max()})
    out = pd.DataFrame(out).set_index(["seed", "fold"])
    op = rows[rows["rule"] == "recall target 0.80"].set_index(["seed", "fold"])
    out["nested: Critical recall"] = op["prof_recall_critical"]
    out["nested: Critical precision"] = op["prof_precision_critical"]
    out["nested: flagged"] = op["flagged_critical"]
    argmax = rows[(rows["setup"] == "nested, uncalibrated") & (rows["rule"] == "argmax")].set_index(["seed", "fold"])
    out["macro-F1 (most likely class)"] = argmax["prof_macro_f1"]
    return out


def compare(base, new):
    """base and new are per_fold tables. Returns means, the change, and in how many of the folds the new one is better."""
    assert base.index.equals(new.index)
    diff = new - base
    better = (diff > 0).sum()
    better["nested: flagged"] = (diff["nested: flagged"] < 0).sum()     # fewer flags is better
    return pd.DataFrame({"baseline": base.mean(), "experiment": new.mean(), "change": diff.mean(),
                         "sd of change": diff.std(), f"folds better (of {len(base)})": better}).round(3)
