"""How relevant are the "similar drug profiles" the app shows?

Each of the 3,788 profiles is used as a query exactly as the app builds it (uses, class, ingredients; never the side
effects or the severity), its own profile is excluded, and the top 3 are compared with 3 random profiles.

    python scripts/evaluate_retrieval.py        -> results/10_retrieval.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eval_utils as eu      # noqa: E402
import ingredients as I      # noqa: E402
import labels as L           # noqa: E402
import retrieval as R        # noqa: E402

warnings.filterwarnings("ignore")
K = 3


def main():
    index = R.ProfileIndex.load()
    t = index.table
    queries = [R.document(r.uses, r.therapeutic, r.composition or None) for r in t.itertuples()]
    sims = index._encode(queries) @ index.embeddings.T
    np.fill_diagonal(sims, -np.inf)                                  # never return the query's own profile
    top = np.argsort(-sims, axis=1)[:, :K]
    rng = np.random.default_rng(0)
    rand = np.array([rng.choice(np.delete(np.arange(len(t)), i), K, replace=False) for i in range(len(t))])

    label = t["label"].values.astype(int)
    effects = [{x.lower() for x in L.split_items(s)} for s in t["side_effects"]]
    ings = [{I.canonical(x) for x in c.split(" + ")} if c else set() for c in t["composition"].astype(str)]

    def measure(neigh):
        rows = []
        for i, ns in enumerate(neigh):
            rows.append({
                "severity": eu.LABELS[label[i]],
                "same severity": np.mean([label[j] == label[i] for j in ns]),
                "shares an ingredient": np.mean([bool(ings[i] & ings[j]) for j in ns]),
                "side-effect overlap (Jaccard)": np.mean(
                    [len(effects[i] & effects[j]) / max(len(effects[i] | effects[j]), 1) for j in ns]),
                "any of 3 is Critical": float(any(label[j] == 2 for j in ns))})
        return pd.DataFrame(rows)

    out = []
    for method, neigh in (("retrieval", top), ("random", rand)):
        m = measure(neigh)
        for group, g in [("all", m)] + list(m.groupby("severity")):
            out.append({"method": method, "queries": group, "n": len(g), **g.drop(columns="severity").mean().round(3)})
    res = pd.DataFrame(out)
    res.to_csv(ROOT / "results" / "10_retrieval.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
