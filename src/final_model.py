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
import nested as N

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


# ----------------------------------------------------------------------------------------
# Version 3: calibrated probabilities and a screening threshold (procedure measured in notebook 07)
# ----------------------------------------------------------------------------------------
SCREENING_TARGET = 0.80
BASE_NAMES = ["side-effect count", "habit forming", "therapeutic class", "chemical class", "action class"]


class CalibratedModel(FinalModel):
    """FinalModel whose probabilities are calibrated, with two decision rules:

    screening : Critical when P(Critical) reaches the threshold set for 80% Critical recall
    balanced  : the most likely class
    """

    def __init__(self, base, calibrator, threshold, metadata):
        super().__init__(base.builder, base.model, metadata)
        self.calibrator, self.threshold = calibrator, threshold

    def predict_proba(self, df):
        return self.calibrator.transform(super().predict_proba(df))

    def score(self, name, uses, se_count, habit_forming, therapeutic_class, chemical_class, action_class, composition=None):
        row = one_row(name, uses, se_count, habit_forming, therapeutic_class, chemical_class, action_class, composition)
        p = self.predict_proba(row)
        return {"probabilities": dict(zip(eu.LABELS, p[0].round(4).tolist())),
                "screening": eu.LABELS[int(N.decide(p, self.threshold)[0])],
                "balanced": eu.LABELS[int(p[0].argmax())],
                "threshold": float(self.threshold)}

    def feature_groups(self):
        """A readable group name for every feature column, in the order FeatureBuilder.transform produces them."""
        b = self.builder
        names = list(BASE_NAMES)
        names += ["uses (what the drug treats)"] * len(b.tfidf.vocabulary_)
        names += ["dosage form"] * len(eu.FORMS)
        names += [f"ingredient: {i}" for i in b.cv.get_feature_names_out()]
        for c in list(b.priors_table.columns) + ["prior_coverage"]:
            if c.startswith("llm_"):
                names.append("evidence: language-model side-effect lists")
            elif c.startswith("s_"):
                names.append("evidence: SIDER side-effect database")
            elif c == "prior_coverage":
                names.append("evidence: how many ingredients are known")
            else:
                names.append("evidence: US FDA drug labels")
        return names

    def explain(self, name, uses, se_count, habit_forming, therapeutic_class, chemical_class, action_class,
                composition=None, top=6):
        """What pushed the model towards or away from Critical, grouped (LightGBM feature contributions, log-odds).

        These describe the model before calibration. They show what the model used, not what causes side effects.
        """
        row = one_row(name, uses, se_count, habit_forming, therapeutic_class, chemical_class, action_class, composition)
        X = self.builder.transform(row)
        contrib = self.model.predict(X, pred_contrib=True)[0].reshape(3, X.shape[1] + 1)[2, :-1]
        names = self.feature_groups()
        assert len(names) == len(contrib)
        total = pd.Series(contrib, index=names)
        # an ingredient the drug does not contain is not worth showing on its own: fold those together
        present = {f"ingredient: {i}" for i in str(composition or "").split(" + ")}
        total.index = [n if not n.startswith("ingredient: ") or n in present else "other ingredients (absent)"
                       for n in total.index]
        grouped = total.groupby(level=0).sum()
        return grouped.reindex(grouped.abs().sort_values(ascending=False).index)[:top]


def one_row(name, uses, se_count, habit_forming, therapeutic_class, chemical_class, action_class, composition=None):
    return pd.DataFrame([{
        "name": name, "all_uses": uses, "se_count": se_count, "habit_forming": int(habit_forming),
        "Therapeutic Class": therapeutic_class, "Chemical Class": chemical_class, "Action Class": action_class,
        "composition": composition}])


def fit_calibrated(med, units, priors_file="ingredient_priors_llm.csv", target=SCREENING_TARGET, seeds=(0, 1, 2), log=print):
    """The notebook-07 procedure applied to all data: pick settings, calibrate and set the threshold on strict
    out-of-fold predictions, then refit on everything."""
    N.use_priors(priors_file)
    spec = {"dosage": True, "ingredients": True, "priors": True}
    y, w = units["label"].values, (units["n_unit"] / units["n_profile"]).values
    folds = [(s, tr, te, *eu.build_features(units.iloc[tr], units.iloc[te], spec))
             for s, _, tr, te in eu.make_folds(units, "strict", 5, seeds)]
    oof = {}
    for name, params in N.CONFIGS.items():
        p = {s: np.zeros((len(units), 3)) for s in seeds}
        for s, tr, te, Xtr, Xte in folds:
            p[s][te] = N.fit_lgbm(params, Xtr, y[tr], w[tr], s).predict_proba(Xte)
        oof[name] = np.vstack([p[s] for s in seeds])
        log(f"  {name}: done")
    yy, ww = np.tile(y, len(seeds)), np.tile(w, len(seeds))
    scores = {n: eu.metrics(yy, p.argmax(1), ww)["macro_f1"] for n, p in oof.items()}
    best = max(scores, key=scores.get)
    calibrator = N.Calibrator().fit(oof[best], yy, ww)
    threshold = N.threshold_for_recall(calibrator.transform(oof[best])[:, 2], yy == 2, ww, target)
    base = fit_final(med, units, params=N.CONFIGS[best], priors_file=priors_file)
    meta = dict(base.metadata, version="3.0", settings=best, temperature=calibrator.temperature,
                screening_target=target, screening_threshold=threshold,
                evaluation="nested strict grouped CV, results/07_nested_folds.csv: calibrated screening mode "
                           "Critical recall 0.845, precision 0.19; balanced mode macro-F1 0.680")
    return CalibratedModel(base, calibrator, threshold, meta)
