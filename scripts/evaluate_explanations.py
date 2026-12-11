"""Do the written explanations stick to the evidence they were given?

For a random sample of drug profiles (equal numbers per severity), build the same prompt the app builds for a drug that
is not in the dataset, generate the explanation, and check automatically:
  - grounding: of the side-effect terms the explanation mentions, how many appear in the evidence it was given;
  - severity: whether it states the severity it was told, and does not state a different one first.
The check is a term match, so it can miss paraphrases and cannot judge clinical correctness. All texts are saved for a
person to read.

    GROQ_API=... python scripts/evaluate_explanations.py --per-class 10
    -> results/11_explanations.jsonl, results/11_explanations_summary.csv
"""
import argparse
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eval_utils as eu      # noqa: E402
import explain as X          # noqa: E402
import final_model as fm     # noqa: E402
import labels as L           # noqa: E402
import retrieval as R        # noqa: E402

warnings.filterwarnings("ignore")


def vocabulary(table):
    """Every side-effect term in the dataset, without bracketed definitions."""
    terms = set()
    for text in table["side_effects"]:
        for item in L.split_items(text):
            term = re.sub(r"\s*\(.*?\)", "", item.lower()).strip()
            if len(term) > 3:
                terms.add(term)
    return sorted(terms, key=len, reverse=True)


def mentioned(text, terms):
    """Vocabulary terms found in `text`, longest first so that 'stomach pain' is not also counted as 'pain'."""
    t, found = text.lower(), []
    for term in terms:
        pattern = r"\b" + re.escape(term) + r"\b"
        if re.search(pattern, t):
            found.append(term)
            t = re.sub(pattern, " ", t)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=10)
    args = ap.parse_args()
    if not os.environ.get("GROQ_API"):
        sys.exit("Set the GROQ_API environment variable.")

    model = fm.load(ROOT / "models" / "adr_severity_v3.joblib")
    index = R.ProfileIndex.load()
    t = index.table
    terms = vocabulary(t)
    sample = pd.concat([g.sample(args.per_class, random_state=0) for _, g in t.groupby("label")])

    records = []
    for pid, r in sample.iterrows():
        composition = r["composition"] or None
        score = model.score(r["examples"][0], r["uses"], 6, 0, r["therapeutic"], r["chemical"], r["action"], composition)
        similar = index.search(R.document(r["uses"], r["therapeutic"], composition), k=3, exclude_profile=pid)
        prompt = X.build_prompt(r["examples"][0], r["uses"], composition, r["therapeutic"], score["probabilities"],
                                score["screening"], "screening", similar)
        text, error = None, None
        for attempt in range(4):
            try:
                text = X.generate(prompt)
                break
            except Exception as e:                       # rate limits: wait and retry
                error = type(e).__name__
                time.sleep(20)
        if text is None:
            records.append({"profile_id": int(pid), "error": error})
            continue
        said = mentioned(text, terms)
        given = prompt.lower()
        unsupported = [m for m in said if m not in given]
        stated = [s for s in eu.LABELS if re.search(r"\b" + s + r"\b", text, re.I)]
        records.append({"profile_id": int(pid), "severity_given": score["screening"], "prompt": prompt,
                        "explanation": text, "terms_mentioned": said, "terms_unsupported": unsupported,
                        "states_given_severity": score["screening"] in stated,
                        "words": len(text.split())})
        print(f"{len(records)}/{len(sample)}  unsupported {len(unsupported)}/{len(said)}", flush=True)
        time.sleep(2)

    with open(ROOT / "results" / "11_explanations.jsonl", "w") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in records)
    ok = [r for r in records if r.get("explanation")]
    n_said = sum(len(r["terms_mentioned"]) for r in ok)
    n_bad = sum(len(r["terms_unsupported"]) for r in ok)
    summary = pd.DataFrame([
        ("explanations generated", len(ok)),
        ("failed requests", len(records) - len(ok)),
        ("side-effect terms mentioned", n_said),
        ("share supported by the given evidence", round(1 - n_bad / max(n_said, 1), 3)),
        ("explanations with no unsupported term", round(np.mean([not r["terms_unsupported"] for r in ok]), 3)),
        ("states the severity it was given", round(np.mean([r["states_given_severity"] for r in ok]), 3)),
        ("mean length (words)", round(np.mean([r["words"] for r in ok]))),
        ("model", X.MODEL)], columns=["measure", "value"])
    summary.to_csv(ROOT / "results" / "11_explanations_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
