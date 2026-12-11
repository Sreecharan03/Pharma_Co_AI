"""Nested grouped cross-validation for the severity model.

Outer loop: the same strict folds as every earlier result (eu.make_folds, seeds 0-2, 5 folds), so numbers compare
directly. Inside each outer training set only (strict grouping again):
  1. choose LightGBM settings from CONFIGS by pooled inner out-of-fold macro-F1 (profile-weighted);
  2. fit a calibrator on the chosen settings' inner out-of-fold probabilities;
  3. choose the P(Critical) threshold that reaches each recall target on those calibrated probabilities.
The outer test fold is used only to measure.

Calibration is temperature plus a per-class shift, fixed in advance: training uses class-balanced weights, which
raise the rare classes' probabilities, and a temperature alone cannot undo that.
"""
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.model_selection import StratifiedGroupKFold

import eval_utils as eu

# The six candidates compared in notebook 05, cell 3
CONFIGS = {
    "default 31 leaves": dict(n_estimators=300, learning_rate=0.1, num_leaves=31, min_child_samples=10,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8),
    "shallow 15 leaves": dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.5),
    "small 7 leaves": dict(n_estimators=400, learning_rate=0.05, num_leaves=7, min_child_samples=30, subsample=0.7,
                           subsample_freq=1, colsample_bytree=0.5, reg_lambda=5),
    "regularised 15 leaves": eu.LGBM_FINAL,
    "very small 4 leaves": dict(n_estimators=500, learning_rate=0.05, num_leaves=4, min_child_samples=40,
                                subsample=0.7, subsample_freq=1, colsample_bytree=0.4, reg_lambda=10),
    "extra-trees 31 leaves": dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                  subsample=0.7, subsample_freq=1, colsample_bytree=0.4, extra_trees=True,
                                  reg_lambda=5),
}
TARGETS = (0.60, 0.70, 0.80, 0.90)
OLD_THRESHOLDS = {"standard": 0.50, "high_sensitivity": 0.30}   # the app's current fixed cut-offs


def use_priors(file):
    """Make eu.build_features use this priors table (it reads a module-level cache)."""
    eu._PRIORS.clear()
    eu._PRIORS.update(table=pd.read_csv(eu.PROC / file, index_col=0), cache={})


def fit_lgbm(params, X, y, w_unit, seed):
    model = LGBMClassifier(n_jobs=4, random_state=seed, verbose=-1, **params)
    return model.fit(X, y, sample_weight=eu.weighted_balance(y, w_unit))


class Calibrator:
    """softmax(log p / T + b), with b[MILD] = 0. Fitted by weighted log loss."""

    def fit(self, p, y, w):
        z, y, w = np.log(np.clip(p, 1e-9, 1)), np.asarray(y), np.asarray(w, float)

        def nll(theta):
            lp = log_softmax(z / np.exp(theta[0]) + np.r_[0.0, theta[1:]], axis=1)
            return -(w * lp[np.arange(len(y)), y]).sum() / w.sum()

        self.theta = minimize(nll, np.zeros(3), method="L-BFGS-B").x
        return self

    @property
    def temperature(self):
        return float(np.exp(self.theta[0]))

    def transform(self, p):
        z = np.log(np.clip(p, 1e-9, 1))
        return softmax(z / np.exp(self.theta[0]) + np.r_[0.0, self.theta[1:]], axis=1)


def threshold_for_recall(p_crit, is_crit, w, target):
    """Highest threshold whose weighted Critical recall is at least `target`."""
    p, wp = np.asarray(p_crit)[is_crit], np.asarray(w, float)[is_crit]
    order = np.argsort(-p)
    reached = np.cumsum(wp[order]) >= target * wp.sum() - 1e-12
    return float(p[order][np.argmax(reached)])


def decide(p, threshold):
    """Critical when P(Critical) >= threshold, otherwise the more likely of Mild and Moderate."""
    out = np.where(p[:, 1] >= p[:, 0], 1, 0)
    out[p[:, 2] >= threshold] = 2
    return out


def prob_metrics(y, p, w):
    """Weighted log loss, multiclass Brier score, top-label ECE (10 bins) and Critical-class ECE."""
    y, w = np.asarray(y), np.asarray(w, float) / np.sum(w)
    onehot = np.eye(3)[y]

    def ece(conf, hit):
        bins = np.minimum((conf * 10).astype(int), 9)
        return sum(abs((w[bins == b] * (hit[bins == b] - conf[bins == b])).sum()) for b in range(10))

    return {"log_loss": float(-(w * np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))).sum()),
            "brier": float((w * ((p - onehot) ** 2).sum(1)).sum()),
            "ece_top": float(ece(p.max(1), (p.argmax(1) == y).astype(float))),
            "ece_critical": float(ece(p[:, 2], (y == 2).astype(float)))}


def run(units, spec, seeds=(0, 1, 2), n_outer=5, n_inner=3, targets=TARGETS, log=print):
    """Returns (metrics per outer fold and decision rule, out-of-fold probabilities, choices per outer fold)."""
    rows, oof, choices = [], [], []
    t0 = time.time()
    for seed, fold, tr, te in eu.make_folds(units, "strict", n_outer, seeds):
        train, test = units.iloc[tr], units.iloc[te]
        ytr, yte = train["label"].values, test["label"].values
        w_tr = (train["n_unit"] / train["n_profile"]).values
        w_prof, w_med = (test["n_unit"] / test["n_profile"]).values, test["n_unit"].values.astype(float)

        # ---- inner loop: training units only
        groups = pd.factorize(train["strict_group"])[0]
        inner = list(StratifiedGroupKFold(n_inner, shuffle=True, random_state=seed)
                     .split(np.zeros(len(train)), ytr, groups))
        feats = [eu.build_features(train.iloc[a], train.iloc[b], spec) for a, b in inner]
        inner_p = {}
        for name, params in CONFIGS.items():
            p = np.zeros((len(train), 3))
            for (a, b), (Xa, Xb) in zip(inner, feats):
                p[b] = fit_lgbm(params, Xa, ytr[a], w_tr[a], seed).predict_proba(Xb)
            inner_p[name] = p
        inner_f1 = {n: eu.metrics(ytr, p.argmax(1), w_tr)["macro_f1"] for n, p in inner_p.items()}
        best = max(inner_f1, key=inner_f1.get)
        cal = Calibrator().fit(inner_p[best], ytr, w_tr)
        p_in = cal.transform(inner_p[best])
        thresholds = {t: threshold_for_recall(p_in[:, 2], ytr == 2, w_tr, t) for t in targets}

        # ---- outer test fold: measure only
        Xtr, Xte = eu.build_features(train, test, spec)
        raw = fit_lgbm(CONFIGS[best], Xtr, ytr, w_tr, seed).predict_proba(Xte)
        cal_p = cal.transform(raw)
        old = fit_lgbm(eu.LGBM_FINAL, Xtr, ytr, w_tr, seed).predict_proba(Xte)   # the current fixed setup

        rules = {
            ("old", "argmax"): (old, old.argmax(1)),
            ("old", "P(Critical) >= 0.50"): (old, decide(old, OLD_THRESHOLDS["standard"])),
            ("old", "P(Critical) >= 0.30"): (old, decide(old, OLD_THRESHOLDS["high_sensitivity"])),
            ("nested, uncalibrated", "argmax"): (raw, raw.argmax(1)),
            ("nested, calibrated", "argmax"): (cal_p, cal_p.argmax(1)),
        }
        for t, thr in thresholds.items():
            rules[("nested, calibrated", f"recall target {t:.2f}")] = (cal_p, decide(cal_p, thr))
        for (setup, rule), (p, pred) in rules.items():
            rows.append(dict(setup=setup, rule=rule, seed=seed, fold=fold,
                             flagged_critical=float(np.average(pred == 2, weights=w_prof)),
                             **{"prof_" + k: v for k, v in eu.metrics(yte, pred, w_prof).items()},
                             **{"med_" + k: v for k, v in eu.metrics(yte, pred, w_med).items()},
                             **{"prob_" + k: v for k, v in prob_metrics(yte, p, w_prof).items()}))
        choices.append(dict(seed=seed, fold=fold, chosen=best, temperature=cal.temperature,
                            bias_moderate=cal.theta[1], bias_critical=cal.theta[2],
                            **{f"inner_f1 {n}": v for n, v in inner_f1.items()},
                            **{f"threshold {t:.2f}": v for t, v in thresholds.items()}))
        oof.append(pd.DataFrame({"unit": te, "seed": seed, "fold": fold, "label": yte, "w_prof": w_prof,
                                 **{f"old_{c}": old[:, i] for i, c in enumerate(eu.LABELS)},
                                 **{f"raw_{c}": raw[:, i] for i, c in enumerate(eu.LABELS)},
                                 **{f"cal_{c}": cal_p[:, i] for i, c in enumerate(eu.LABELS)}}))
        log(f"seed {seed} fold {fold}: chose {best}, T={cal.temperature:.2f}  ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True), pd.DataFrame(choices)
