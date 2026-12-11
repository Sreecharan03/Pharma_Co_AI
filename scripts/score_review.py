"""Score the pharmacist review: agreement between reviewers, and between the reviewers and the rule.

    python scripts/score_review.py reviewer1.csv reviewer2.csv

Each file is a filled copy of docs/review/review_sheet.csv. Quadratic-weighted kappa (severity is ordered).
The rule is compared on the profiles where both reviewers agree, reweighted to the dataset's class shares.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
ORDER = {"MILD": 0, "MODERATE": 1, "CRITICAL": 2}
COLUMN = "severity (MILD / MODERATE / CRITICAL)"


def read(path):
    s = pd.read_csv(path).set_index("id")[COLUMN].astype(str).str.strip().str.upper()
    bad = s[~s.isin(ORDER)]
    if len(bad):
        sys.exit(f"{path}: {len(bad)} rows are empty or not MILD/MODERATE/CRITICAL, e.g. {list(bad.index[:5])}")
    return s.map(ORDER)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = read(sys.argv[1]), read(sys.argv[2])
    key = pd.read_csv(ROOT / "docs" / "review" / "rule_labels.csv").set_index("id")
    rule = key["rule_label"].map(ORDER)
    a, b = a.loc[rule.index], b.loc[rule.index]
    print(f"Reviewer vs reviewer: kappa {cohen_kappa_score(a, b, weights='quadratic'):.3f}, "
          f"exact agreement {(a == b).mean():.1%}")
    agreed = a[a == b].index
    w = key.loc[agreed, "weight"]
    print(f"Rule vs reviewers ({len(agreed)} agreed profiles): kappa "
          f"{cohen_kappa_score(a[agreed], rule[agreed], weights='quadratic', sample_weight=w):.3f}")
    print(classification_report(a[agreed], rule[agreed], labels=[0, 1, 2], target_names=list(ORDER),
                                sample_weight=w, digits=3, zero_division=0))


if __name__ == "__main__":
    main()
