"""Shared helpers for leak-free evaluation of the ADR severity model (v2).

Unit of analysis: (profile, composition group, dosage form). A profile is a set of medicines with
identical uses, side-effect text, classes and habit-forming status; all medicines in a profile share one
label. Splits keep whole groups on one side, with four choices of group:

  profile      - a drug profile never appears in both train and test
  composition  - an active-ingredient combination never appears in both
  indication   - a uses text never appears in both (unseen condition)
  strict       - profiles and compositions merged into connected groups, so neither crosses a split
"""
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

LABELS = ["MILD", "MODERATE", "CRITICAL"]
CAT_COLS = ["Therapeutic Class", "Chemical Class", "Action Class"]

FORM_PATTERNS = {
    "tablet": r"\b(tablet|tab|tablets|sr|er|xr|md|dt|chewable)\b",
    "capsule": r"\b(capsule|cap|capsules)\b",
    "syrup": r"\b(syrup|suspension|susp|liquid|solution|elixir|oral)\b",
    "injection": r"\b(injection|inj|infusion|vial|ampoule|iv)\b",
    "topical": r"\b(cream|gel|ointment|lotion|paint|oil|shampoo|spray|foam)\b",
    "drops": r"\b(drop|drops|eye|ear|nasal)\b",
    "powder": r"\b(powder|sachet|granules)\b",
    "inhaler": r"\b(inhaler|respules|rotacap|nebuliser|nebulizer)\b",
    "kit": r"\b(kit|combipack)\b",
}
FORMS = list(FORM_PATTERNS) + ["other"]


def dosage_form(name: str) -> str:
    """First matching dosage form in the lower-cased drug name (dict order decides ties)."""
    for form, pat in FORM_PATTERNS.items():
        if re.search(pat, name):
            return form
    return "other"


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------
def strict_groups(profile_id, group_composition):
    """Connected components of the bipartite graph profile -- composition group."""
    profile_id = np.asarray(profile_id)
    cats, cidx = np.unique(np.asarray(group_composition), return_inverse=True)
    n_prof = int(profile_id.max()) + 1
    edges = pd.DataFrame({"p": profile_id, "c": cidx}).drop_duplicates()
    n = n_prof + len(cats)
    graph = coo_matrix((np.ones(len(edges)), (edges["p"].values, n_prof + edges["c"].values)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels[:n_prof][profile_id]


def load_medicines(labels="refined") -> pd.DataFrame:
    """Medicine-level table with profile, composition and strict group ids.

    labels="refined" uses the corrected item-level severity rule (labels_refined.csv, see src/labels.py);
    labels="original" keeps the first project's substring-rule labels. The other set is kept in `label_original`.
    """
    med = pd.read_csv(PROC / "medicines_profiled.csv").fillna("")
    comp = pd.read_csv(PROC / "medicines_composition.csv")
    assert len(med) == len(comp) and (med["profile_id"].values == comp["profile_id"].values).all()
    med["label_original"] = med["label"]
    if labels == "refined":
        ref = pd.read_csv(PROC / "labels_refined.csv")
        assert len(ref) == len(med) and (ref["profile_id"].values == med["profile_id"].values).all()
        med["label"] = ref["label_refined"].values
    med["composition"] = comp["composition_final"].values
    med["group_composition"] = comp["group_composition"].values
    med["strict_group"] = strict_groups(med["profile_id"], med["group_composition"])
    med["form"] = med["name"].map(dosage_form)
    for c in CAT_COLS:
        codes = {v: i for i, v in enumerate(sorted(med[c].astype(str).unique()))}
        med[c + "_enc"] = med[c].astype(str).map(codes)
    return med


def build_units(med: pd.DataFrame) -> pd.DataFrame:
    """One row per (profile, composition group, dosage form) with its medicine count."""
    prof_cols = ["all_uses", "all_side_effects", "se_count", "habit_forming", "label"] + CAT_COLS + [c + "_enc" for c in CAT_COLS]
    prof = med.drop_duplicates("profile_id").set_index("profile_id")[prof_cols]
    units = (med.groupby(["profile_id", "group_composition", "strict_group", "form"], dropna=False)
                .agg(n_unit=("name", "size"), composition=("composition", "first")).reset_index())
    units = units.join(prof, on="profile_id")
    units["n_profile"] = units["profile_id"].map(med.groupby("profile_id").size())
    units["indication"] = pd.factorize(units["all_uses"])[0]
    units["composition"] = units["composition"].replace("", np.nan)
    return units


# ----------------------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------------------
GROUP_COLUMNS = {"profile": "profile_id", "composition": "group_composition",
                 "indication": "indication", "strict": "strict_group"}


def make_folds(units, group="strict", n_splits=5, seeds=(0, 1, 2)):
    """Yield (seed, fold, train_idx, test_idx) as positional indices into `units`."""
    col = GROUP_COLUMNS[group]
    groups = pd.factorize(units[col])[0]
    y = units["label"].values
    for seed in seeds:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(sgkf.split(np.zeros(len(units)), y, groups)):
            yield seed, fold, tr, te


# ----------------------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------------------
def _tfidf_uses():
    return TfidfVectorizer(max_features=200, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           stop_words="english")


def onehot_form(forms):
    return np.stack([(np.asarray(forms) == f) for f in FORMS], 1).astype(float)


_PRIORS = {}


def prior_features(compositions, table=None):
    """Worst-case (max over ingredients) external side-effect priors for each composition; NaN when no evidence.

    Adds `prior_coverage`: share of the composition's ingredients that have external evidence.
    """
    import ingredients as I
    if table is None:
        if "table" not in _PRIORS:
            _PRIORS["table"] = pd.read_csv(PROC / "ingredient_priors.csv", index_col=0)
            _PRIORS["cache"] = {}
        table, cache = _PRIORS["table"], _PRIORS["cache"]
    else:
        cache = {}
    cols = list(table.columns)
    out = np.full((len(compositions), len(cols) + 1), np.nan)
    for i, comp in enumerate(compositions):
        if not isinstance(comp, str) or not comp:
            continue
        if comp not in cache:
            ings = [I.canonical(x) for x in comp.split(" + ")]
            sub = table.reindex(ings)
            covered = sub.notna().any(axis=1)
            vals = sub.max(axis=0, skipna=True).values if covered.any() else np.full(len(cols), np.nan)
            cache[comp] = np.append(vals, covered.mean())
        out[i] = cache[comp]
    return out


def build_features(train, test, spec):
    """Dense features for unit rows. TF-IDF and ingredient vocabularies are fitted on training rows only.

    spec keys: dosage (bool), ingredients (bool), flags (bool), priors (bool: external side-effect priors)
    """
    tr, te = [], []
    base = ["se_count", "habit_forming"] + [c + "_enc" for c in CAT_COLS]
    tr.append(train[base].values.astype(float)); te.append(test[base].values.astype(float))

    profiles_tr = train.drop_duplicates("profile_id")          # fit text models on unique profiles
    tfidf = _tfidf_uses().fit(profiles_tr["all_uses"].str.lower())
    tr.append(tfidf.transform(train["all_uses"].str.lower()).toarray())
    te.append(tfidf.transform(test["all_uses"].str.lower()).toarray())

    if spec.get("dosage"):
        tr.append(onehot_form(train["form"])); te.append(onehot_form(test["form"]))
    if spec.get("flags"):
        tr.append((train["se_count"].values >= 10).astype(float)[:, None])
        te.append((test["se_count"].values >= 10).astype(float)[:, None])
    if spec.get("ingredients"):
        cv = CountVectorizer(tokenizer=lambda s: s.split(" + "), token_pattern=None, lowercase=False,
                             binary=True, min_df=spec.get("ingredient_min_df", 5))
        comp_tr = train["composition"].fillna("").astype(str)
        comp_te = test["composition"].fillna("").astype(str)
        tr.append(cv.fit_transform(comp_tr).toarray().astype(float))
        te.append(cv.transform(comp_te).toarray().astype(float))
    if spec.get("priors"):
        tr.append(prior_features(train["composition"].values))
        te.append(prior_features(test["composition"].values))
    return np.hstack(tr), np.hstack(te)


# ----------------------------------------------------------------------------------------
# Models and metrics
# ----------------------------------------------------------------------------------------
def weighted_balance(y, base_w):
    """Class-balanced weights on top of per-row weights."""
    y = np.asarray(y)
    base_w = np.asarray(base_w, dtype=float)
    totals = {c: base_w[y == c].sum() for c in np.unique(y)}
    return base_w * np.array([base_w.sum() / (len(totals) * totals[c]) for c in y])


def model_zoo(seed=0):
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier
    return {
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=5, gamma=0.1, reg_alpha=0.1,
                                 reg_lambda=1.0, objective="multi:softprob", eval_metric="mlogloss",
                                 tree_method="hist", n_jobs=-1, random_state=seed),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=31, min_child_samples=10,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=4,
                                   random_state=seed, verbose=-1),
        "CatBoost": CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, verbose=0, thread_count=4,
                                       random_seed=seed, allow_writing_files=False),
    }


def metrics(y_true, y_pred, w=None):
    rec = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2], sample_weight=w, zero_division=0)
    prec = precision_score(y_true, y_pred, average=None, labels=[0, 1, 2], sample_weight=w, zero_division=0)
    return {"acc": accuracy_score(y_true, y_pred, sample_weight=w),
            "macro_f1": f1_score(y_true, y_pred, average="macro", sample_weight=w),
            "recall_mild": rec[0], "recall_moderate": rec[1], "recall_critical": rec[2],
            "precision_critical": prec[2]}


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.t


def run_variant(units, spec, group="strict", seeds=(0, 1, 2), model_names=("XGBoost", "LightGBM", "CatBoost"),
                n_splits=5, label=""):
    """Grouped CV. Each training profile has total weight 1 (then classes are balanced).

    Reports medicine-weighted metrics (`med_*`) and profile-weighted metrics (`prof_*`).
    """
    rows = []
    for seed, fold, tr, te in make_folds(units, group, n_splits, seeds):
        train, test = units.iloc[tr], units.iloc[te]
        Xtr, Xte = build_features(train, test, spec)
        ytr, yte = train["label"].values, test["label"].values
        wtr = weighted_balance(ytr, (train["n_unit"] / train["n_profile"]).values)
        w_med = test["n_unit"].values.astype(float)
        w_prof = (test["n_unit"] / test["n_profile"]).values
        zoo = model_zoo(seed)
        for name in model_names:
            with Timer() as t:
                model = zoo[name]
                model.fit(Xtr, ytr, sample_weight=wtr)
                pred = np.asarray(model.predict(Xte)).astype(int).ravel()
            rows.append(dict(variant=label, group=group, model=name, seed=seed, fold=fold,
                             n_features=Xtr.shape[1], seconds=t.seconds,
                             **{"med_" + k: v for k, v in metrics(yte, pred, w_med).items()},
                             **{"prof_" + k: v for k, v in metrics(yte, pred, w_prof).items()}))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# Final model settings and a single-model runner
# ----------------------------------------------------------------------------------------
# Chosen on separate selection seeds (100, 101) of the strict split; see notebook 05.
LGBM_FINAL = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=30, subsample=0.7,
                  subsample_freq=1, colsample_bytree=0.4, reg_lambda=10, reg_alpha=1)
# The first project's settings: 99.6% training accuracy, i.e. the model memorises its training data.
LGBM_DEFAULT = dict(n_estimators=300, learning_rate=0.1, num_leaves=31, min_child_samples=10, subsample=0.8,
                    subsample_freq=1, colsample_bytree=0.8)


def run_lgbm(units, spec, params, group="strict", seeds=(0, 1, 2), n_splits=5, label=""):
    """Grouped CV with one LightGBM configuration. Same weighting and metrics as `run_variant`."""
    from lightgbm import LGBMClassifier
    rows = []
    for seed, fold, tr, te in make_folds(units, group, n_splits, seeds):
        train, test = units.iloc[tr], units.iloc[te]
        Xtr, Xte = build_features(train, test, spec)
        ytr, yte = train["label"].values, test["label"].values
        wtr = weighted_balance(ytr, (train["n_unit"] / train["n_profile"]).values)
        model = LGBMClassifier(n_jobs=4, random_state=seed, verbose=-1, **params).fit(Xtr, ytr, sample_weight=wtr)
        pred = np.asarray(model.predict(Xte)).astype(int).ravel()
        w_med, w_prof = test["n_unit"].values.astype(float), (test["n_unit"] / test["n_profile"]).values
        rows.append(dict(variant=label, group=group, seed=seed, fold=fold, n_features=Xtr.shape[1],
                         **{"med_" + k: v for k, v in metrics(yte, pred, w_med).items()},
                         **{"prof_" + k: v for k, v in metrics(yte, pred, w_prof).items()}))
    return pd.DataFrame(rows)
