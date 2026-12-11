"""Rule-aware severity model.

The labels are a deterministic rule over the side-effect text, the habit-forming flag and the side-effect count:
  CRITICAL  if the text has a critical item;
  MODERATE  else if habit-forming, or 10+ side effects, or the text has a moderate item;
  MILD      otherwise.
Habit-forming and the count are inputs, so only two things are unknown: (A) does the text have a critical item,
and (B) for medicines where habit/count do not already decide it, does it have a moderate item.
We model exactly those two binary targets and apply the rule.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import eval_utils as eu
import labels as L


def rule_targets(units):
    """y_crit (label == CRITICAL) and y_mod (text has a moderate item), both computed per unit."""
    y_crit = (units["label"].values == 2)
    has_mod = np.array([any(L.classify_item(i) == "moderate" for i in L.split_items(t))
                        for t in units["all_side_effects"]])
    return y_crit, has_mod


# Regularised LightGBM settings, chosen on separate selection seeds (100, 101) of the strict split.
# The earlier default (31 leaves, 300 trees, lr 0.1) memorised the training data (99.6% training accuracy).
LGBM_PARAMS = eu.LGBM_FINAL
LGBM_DEFAULT = eu.LGBM_DEFAULT
PARAMS = {"current": LGBM_PARAMS}


def _lgbm(seed):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_jobs=4, random_state=seed, verbose=-1, **PARAMS["current"])


def tune_threshold(p, y, w, beta=2.0):
    """Probability threshold that maximises F-beta for the positive class (beta > 1 favours recall)."""
    best_t, best = 0.5, -1.0
    for t in np.concatenate([np.geomspace(0.0005, 0.05, 30), np.arange(0.05, 0.96, 0.025)]):
        pred = p >= t
        tp = (w * (pred & y)).sum(); fp = (w * (pred & ~y)).sum(); fn = (w * (~pred & y)).sum()
        if tp == 0:
            continue
        prec, rec = tp / (tp + fp), tp / (tp + fn)
        f = (1 + beta ** 2) * prec * rec / (beta ** 2 * prec + rec)
        if f > best:
            best, best_t = f, t
    return best_t


def predict_rule(p_crit, p_mod, habit, count, t_crit, t_mod=0.5):
    """Apply the labelling rule to the two predicted probabilities."""
    decided_moderate = (habit == 1) | (count >= 10)
    pred = np.zeros(len(p_crit), dtype=int)
    pred[decided_moderate | (p_mod >= t_mod)] = 1
    pred[p_crit >= t_crit] = 2
    return pred


def run_rule_aware(units, spec, group="strict", seeds=(0, 1, 2), n_splits=5, beta=2.0, label=""):
    """Compare the plain 3-class model with the rule-aware model (untuned and tuned) on identical folds."""
    y_crit_all, y_mod_all = rule_targets(units)
    group_col = eu.GROUP_COLUMNS[group]
    rows = []
    for seed, fold, tr, te in eu.make_folds(units, group, n_splits, seeds):
        train, test = units.iloc[tr], units.iloc[te]
        Xtr, Xte = eu.build_features(train, test, spec)
        ytr, yte = train["label"].values, test["label"].values
        w_unit = (train["n_unit"] / train["n_profile"]).values
        w_med, w_prof = test["n_unit"].values.astype(float), (test["n_unit"] / test["n_profile"]).values
        habit_te, count_te = test["habit_forming"].values, test["se_count"].values

        # A: critical-or-not, all training units
        yc_tr = y_crit_all[tr]
        wc = eu.weighted_balance(yc_tr.astype(int), w_unit)
        model_a = _lgbm(seed).fit(Xtr, yc_tr, sample_weight=wc)
        p_crit = model_a.predict_proba(Xte)[:, 1]

        # B: moderate item present, only where habit/count do not already decide it and the unit is not critical
        sel = (train["habit_forming"].values == 0) & (train["se_count"].values < 10) & ~yc_tr
        ym_tr = y_mod_all[tr][sel]
        wm = eu.weighted_balance(ym_tr.astype(int), w_unit[sel])
        model_b = _lgbm(seed).fit(Xtr[sel], ym_tr, sample_weight=wm)
        p_mod = model_b.predict_proba(Xte)[:, 1]

        # threshold for A from an inner grouped CV on the training units only
        inner_groups = pd.factorize(train[group_col])[0]
        oof = np.zeros(len(train))
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        for itr, iva in inner.split(np.zeros(len(train)), yc_tr.astype(int), inner_groups):
            m = _lgbm(seed).fit(Xtr[itr], yc_tr[itr], sample_weight=eu.weighted_balance(yc_tr[itr].astype(int), w_unit[itr]))
            oof[iva] = m.predict_proba(Xtr[iva])[:, 1]
        t_crit = tune_threshold(oof, yc_tr, w_unit, beta)

        # plain 3-class LightGBM for reference
        direct = _lgbm(seed)
        direct.fit(Xtr, ytr, sample_weight=eu.weighted_balance(ytr, w_unit))
        preds = {
            "direct 3-class": np.asarray(direct.predict(Xte)).astype(int).ravel(),
            "rule-aware (threshold 0.5)": predict_rule(p_crit, p_mod, habit_te, count_te, 0.5),
            "rule-aware (tuned threshold)": predict_rule(p_crit, p_mod, habit_te, count_te, t_crit),
        }
        for name, pred in preds.items():
            rows.append(dict(variant=label, method=name, group=group, seed=seed, fold=fold, t_crit=t_crit,
                             **{"med_" + k: v for k, v in eu.metrics(yte, pred, w_med).items()},
                             **{"prof_" + k: v for k, v in eu.metrics(yte, pred, w_prof).items()}))
    return pd.DataFrame(rows)
