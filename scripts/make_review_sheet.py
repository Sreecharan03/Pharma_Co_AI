"""Make the blinded sheet for the pharmacist check of the severity labels.

Samples 60 profiles per rule label (so Critical is well represented), shuffles them, and writes
  docs/review/review_sheet.csv   give one copy to each reviewer: they fill the `severity` column
  docs/review/rule_labels.csv    the answer key: do NOT show it to reviewers

    python scripts/make_review_sheet.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eval_utils as eu      # noqa: E402
import retrieval as R        # noqa: E402

PER_CLASS = 60


def main():
    t = R.ProfileIndex.load().table
    sample = pd.concat([g.sample(PER_CLASS, random_state=0) for _, g in t.groupby("label")])
    sample = sample.sample(frac=1, random_state=1)
    out = ROOT / "docs" / "review"
    out.mkdir(parents=True, exist_ok=True)
    ids = [f"R{i:03d}" for i in range(1, len(sample) + 1)]
    pd.DataFrame({"id": ids, "example medicine": sample["examples"].str[0], "ingredients": sample["composition"],
                  "uses": sample["uses"], "listed side effects": sample["side_effects"],
                  "severity (MILD / MODERATE / CRITICAL)": "", "comment": ""}).to_csv(out / "review_sheet.csv", index=False)
    share = t["label"].value_counts(normalize=True)           # needed to reweight the oversampled sample
    pd.DataFrame({"id": ids, "profile_id": sample.index, "rule_label": [eu.LABELS[int(x)] for x in sample["label"]],
                  "weight": [share[x] / (PER_CLASS / len(sample)) for x in sample["label"]]}
                 ).to_csv(out / "rule_labels.csv", index=False)
    print(f"wrote {len(sample)} profiles to {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
