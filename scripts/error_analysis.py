"""Why is Critical precision limited? Uses the out-of-fold predictions of notebook 07 (screening mode).

    python scripts/error_analysis.py
    -> results/12_recall_by_effect.csv, results/12_by_ingredient_familiarity.csv, results/12_diagnosis.csv
"""
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
import eval_utils as eu      # noqa: E402
import ingredients as I      # noqa: E402
import labels as L           # noqa: E402

warnings.filterwarnings("ignore")
KINDS = {"bleeding": r"bleed|hemorrh", "heart rhythm / heart": r"arrhythm|fibrillation|infarct|cardiac|heart failure",
         "liver": r"liver|hepat|jaundice", "seizure": r"seizure|convuls", "kidney": r"kidney|renal",
         "allergy / skin": r"anaphyla|toxic epidermal", "blood cells": r"agranulo", "breathing": r"respiratory",
         "clot / stroke": r"thrombo|embol|stroke"}


def split(composition):
    return [I.canonical(x) for x in composition.split(" + ")] if isinstance(composition, str) and composition else []


def same_ingredient_ceiling(units):
    """Predict each profile's Critical label from OTHER profiles with exactly the same ingredients (majority vote)."""
    p = units.drop_duplicates(["composition", "profile_id"]).dropna(subset=["composition"])
    tp = fp = fn = 0
    for _, g in p.groupby("composition"):
        if g["profile_id"].nunique() < 2:
            continue
        y = (g["label"].values == 2)
        for i in range(len(y)):
            pred = np.delete(y, i).mean() >= 0.5
            tp, fp, fn = tp + (pred & y[i]), fp + (pred & ~y[i]), fn + ((not pred) & y[i])
    return tp / (tp + fn), tp / (tp + fp)


def main():
    units = eu.build_units(eu.load_medicines("refined"))
    o = pd.read_csv(RES / "07_nested_oof.csv.gz")
    ch = pd.read_csv(RES / "07_nested_choices.csv").set_index(["seed", "fold"])
    thr = np.array([ch.loc[(s, f), "threshold 0.80"] for s, f in zip(o["seed"], o["fold"])])
    o["flag"], o["crit"] = o["cal_CRITICAL"] >= thr, o["label"] == 2
    u = units.iloc[o["unit"].values].reset_index(drop=True)
    w = o["w_prof"].values

    # 1. recall by kind of serious effect
    rows = []
    for kind, pattern in KINDS.items():
        m = o["crit"].values & np.array([any(L.classify_item(i) == "critical" and re.search(pattern, i.lower())
                                             for i in L.split_items(t)) for t in u["all_side_effects"]])
        rows.append({"effect": kind, "share of Critical drugs": w[m].sum() / w[o["crit"]].sum(),
                     "recall": np.average(o["flag"][m], weights=w[m])})
    pd.DataFrame(rows).round(3).to_csv(RES / "12_recall_by_effect.csv", index=False)

    # 2. does it matter whether the ingredients were seen in training?
    status, history = np.empty(len(o), dtype=object), np.zeros(len(o))
    for seed, fold, tr, _ in eu.make_folds(units):
        t = units.iloc[tr]
        tw = (t["n_unit"] / t["n_profile"]).values
        total, critical = defaultdict(float), defaultdict(float)
        prior = np.average(t["label"] == 2, weights=tw)
        for comp, label, weight in zip(t["composition"], t["label"], tw):
            for ing in split(comp):
                total[ing] += weight
                critical[ing] += weight * (label == 2)
        for k in np.where((o["seed"] == seed) & (o["fold"] == fold))[0]:
            seen = [x for x in split(u["composition"][k]) if x in total]
            history[k] = max([(critical[x] + 2 * prior) / (total[x] + 2) for x in seen], default=prior)
            status[k] = ("never seen in training" if not seen else
                         "seen in a Critical drug" if any(critical[x] > 0 for x in seen) else "seen, never Critical")
    o["status"], o["history"] = status, history
    rows = []
    for name, g in o.groupby("status"):
        c, f = g[g["crit"]], g[g["flag"]]
        rows.append({"ingredients": name, "share of drugs": g["w_prof"].sum() / w.sum(),
                     "share of all Critical": c["w_prof"].sum() / w[o["crit"]].sum(),
                     "recall": np.average(c["flag"], weights=c["w_prof"]),
                     "precision": np.average(f["crit"], weights=f["w_prof"])})
    pd.DataFrame(rows).round(3).to_csv(RES / "12_by_ingredient_familiarity.csv", index=False)

    # 3. headline diagnosis numbers
    def prauc(column):
        return o.groupby(["seed", "fold"]).apply(
            lambda g: average_precision_score(g["crit"], g[column], sample_weight=g["w_prof"])).mean()
    recall, precision = same_ingredient_ceiling(units)
    false_alarm = (o["flag"] & ~o["crit"]).values
    pd.DataFrame([
        ("PR-AUC, current model", prauc("cal_CRITICAL")),
        ("PR-AUC, ingredient history alone", prauc("history")),
        ("same-ingredient vote: Critical recall", recall),
        ("same-ingredient vote: Critical precision", precision),
        ("false alarms that are labelled Moderate", np.average(o["label"][false_alarm] == 1, weights=w[false_alarm])),
    ], columns=["measure", "value"]).round(3).to_csv(RES / "12_diagnosis.csv", index=False)
    for name in ("12_recall_by_effect", "12_by_ingredient_familiarity", "12_diagnosis"):
        print(pd.read_csv(RES / f"{name}.csv").to_string(index=False), "\n")


if __name__ == "__main__":
    main()
