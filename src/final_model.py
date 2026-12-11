"""Final severity model: fit on all data, save with its feature pipeline, and score a new drug.

Features (same order as eval_utils.build_features with dosage + ingredients + priors):
  5 numeric (side-effect count, habit-forming, three class codes) | 200 uses TF-IDF | 10 dosage forms |
  ingredient presence (min_df 5) | 42 external side-effect priors (max over the composition's ingredients).
"""
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import CountVectorizer

import eval_utils as eu

ARTIFACT_VERSION = "2.0"
THRESHOLDS = {"standard": 0.50, "high_sensitivity": 0.30}   # P(Critical) cut-offs, see notebook 05 operating points


def split_composition(text):
    """Tokenizer for the ingredient vectoriser (a named function so the fitted pipeline can be pickled)."""
    return text.split(" + ")


def class_code_maps(med):
    """Integer code per class string, identical to eval_utils.load_medicines."""
    return {c: {v: i for i, v in enumerate(sorted(med[c].astype(str).unique()))} for c in eu.CAT_COLS}


class FeatureBuilder:
    def __init__(self, class_codes, priors_table, ingredient_min_df=5):
        self.class_codes, self.priors_table, self.min_df = class_codes, priors_table, ingredient_min_df

    def fit(self, units):
        self.tfidf = eu._tfidf_uses().fit(units.drop_duplicates("profile_id")["all_uses"].str.lower())
        self.cv = CountVectorizer(tokenizer=split_composition, token_pattern=None, lowercase=False,
                                  binary=True, min_df=self.min_df).fit(units["composition"].fillna("").astype(str))
        return self

    def _codes(self, df):
        cols = []
        for c in eu.CAT_COLS:
            cols.append(df[c].astype(str).map(self.class_codes[c]).fillna(-1).values)   # unseen class -> -1
        return np.stack(cols, 1).astype(float)

    def transform(self, df):
        base = np.column_stack([df["se_count"].values.astype(float), df["habit_forming"].values.astype(float),
                                self._codes(df)])
        forms = df["form"] if "form" in df else df["name"].str.lower().map(eu.dosage_form)
        return np.hstack([
            base,
            self.tfidf.transform(df["all_uses"].str.lower()).toarray(),
            eu.onehot_form(forms),
            self.cv.transform(df["composition"].fillna("").astype(str)).toarray().astype(float),
            eu.prior_features(df["composition"].values, table=self.priors_table),
        ])


class FinalModel:
    def __init__(self, builder, model, metadata):
        self.builder, self.model, self.metadata = builder, model, metadata

    def predict_proba(self, df):
        return self.model.predict_proba(self.builder.transform(df))

    def score(self, name, uses, se_count, habit_forming, therapeutic_class, chemical_class, action_class, composition=None):
        """Probabilities and severity for one drug. `composition` is the ingredients joined by ' + ' (or None)."""
        row = pd.DataFrame([{
            "name": name, "all_uses": uses, "se_count": se_count, "habit_forming": int(habit_forming),
            "Therapeutic Class": therapeutic_class, "Chemical Class": chemical_class, "Action Class": action_class,
            "composition": composition}])
        p = self.predict_proba(row)[0]
        out = {"probabilities": dict(zip(eu.LABELS, p.round(4)))}
        for mode, t in THRESHOLDS.items():
            level = 2 if p[2] >= t else int(p[1] >= p[0])
            out[mode] = eu.LABELS[level]
        out["default"] = eu.LABELS[int(np.argmax(p))]
        return out


def fit_final(med, units, params=None, priors_file="ingredient_priors_llm.csv"):
    """Fit the feature pipeline and the model on every unit, with the weighting used in the evaluation."""
    priors = pd.read_csv(eu.PROC / priors_file, index_col=0)
    builder = FeatureBuilder(class_code_maps(med), priors).fit(units)
    X, y = builder.transform(units), units["label"].values
    w = eu.weighted_balance(y, (units["n_unit"] / units["n_profile"]).values)
    model = LGBMClassifier(n_jobs=4, random_state=0, verbose=-1, **(params or eu.LGBM_FINAL)).fit(X, y, sample_weight=w)
    meta = {"version": ARTIFACT_VERSION, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_units": len(units), "n_features": X.shape[1], "labels": eu.LABELS, "thresholds": THRESHOLDS,
            "params": params or eu.LGBM_FINAL,
            "priors_file": priors_file,
            "evaluation": "strict grouped CV, refined labels: macro-F1 0.694, accuracy 0.807 (results/06_llm_priors_strict.csv)"}
    return FinalModel(builder, model, meta)


def save(final, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, path, compress=3)
    return path


def load(path):
    return joblib.load(path)
