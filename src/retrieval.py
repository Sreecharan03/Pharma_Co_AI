"""Similar-case retrieval over drug profiles.

The v1 index held one document per medicine (248,218 near-duplicates), contained the severity label in the text
and was queried with the predicted severity. v2 indexes the 3,788 distinct profiles, never embeds the label or the
brand name, and never puts the prediction in the query, so retrieved cases are independent evidence.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import eval_utils as eu

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_PATH = eu.ROOT / "models" / "profile_index.joblib"
REFERENCE_PATH = eu.ROOT / "models" / "reference.csv.gz"


def build_reference():
    """Medicine-level lookup (name -> uses, classes, count, habit, composition, profile, refined label)."""
    base = pd.read_csv(eu.PROC / "medicines_profiled.csv",
                       usecols=["name", "profile_id", "all_uses", "all_side_effects", "se_count", "habit_forming",
                                "Therapeutic Class", "Chemical Class", "Action Class"]).fillna("")
    comp = pd.read_csv(eu.PROC / "medicines_composition.csv", usecols=["composition_final"])
    ref = pd.read_csv(eu.PROC / "labels_refined.csv", usecols=["label_refined"])
    base["composition"] = comp["composition_final"].fillna("").values
    base["label"] = ref["label_refined"].values
    base["name"] = base["name"].str.lower().str.strip()
    return base


def save_reference(path=REFERENCE_PATH):
    """Write the compact lookup the app reads, so it does not need the large processed CSVs."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    build_reference().to_csv(path, index=False, compression="gzip")
    return Path(path)


def reference_table(path=REFERENCE_PATH):
    """The lookup used by the app (built from the processed CSVs if the compact file is missing)."""
    if Path(path).exists():
        return pd.read_csv(path).fillna("")
    return build_reference()


def profile_table(med):
    """One row per profile with its label (refined), size, example brands and most common composition."""
    g = med.groupby("profile_id")
    prof = g.agg(uses=("all_uses", "first"), side_effects=("all_side_effects", "first"),
                 therapeutic=("Therapeutic Class", "first"), chemical=("Chemical Class", "first"),
                 action=("Action Class", "first"), label=("label", "first"), n_medicines=("name", "size"))
    prof["examples"] = g["name"].agg(lambda s: list(s.value_counts().index[:3]))
    prof["composition"] = g["composition"].agg(
        lambda s: next(iter(s[s.astype(str).str.len() > 0].mode()), ""))
    return prof


def document(uses, therapeutic, composition=None, side_effects=None):
    """The same template is used for profiles and for queries; optional parts are simply left out."""
    parts = [f"Uses: {uses}.", f"Class: {therapeutic}."]
    if composition:
        parts.append(f"Ingredients: {composition}.")
    if side_effects:
        parts.append(f"Side effects: {side_effects}.")
    return " ".join(parts)


class ProfileIndex:
    def __init__(self, table, embeddings, model_name=EMBED_MODEL):
        self.table, self.embeddings, self.model_name = table, embeddings, model_name
        self._encoder = None

    def _encode(self, texts):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    @classmethod
    def build(cls, med):
        table = profile_table(med)
        docs = [document(r.uses, r.therapeutic, r.composition, r.side_effects) for r in table.itertuples()]
        index = cls(table, None)
        index.embeddings = index._encode(docs).astype(np.float32)
        return index

    def search(self, query_document, k=3, exclude_profile=None):
        q = self._encode([query_document])[0]
        sims = self.embeddings @ q
        if exclude_profile is not None and exclude_profile in self.table.index:
            sims[self.table.index.get_loc(exclude_profile)] = -np.inf
        top = np.argsort(-sims)[:k]
        out = []
        for i in top:
            row = self.table.iloc[i]
            out.append({"profile_id": int(self.table.index[i]), "similarity": float(sims[i]),
                        "severity": eu.LABELS[int(row["label"])], "n_medicines": int(row["n_medicines"]),
                        "examples": row["examples"], "uses": row["uses"], "composition": row["composition"],
                        "side_effects": row["side_effects"], "therapeutic": row["therapeutic"]})
        return out

    def save(self, path=INDEX_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"table": self.table, "embeddings": self.embeddings, "model": self.model_name}, path, compress=3)
        return Path(path)

    @classmethod
    def load(cls, path=INDEX_PATH):
        d = joblib.load(path)
        return cls(d["table"], d["embeddings"], d["model"])
