"""How much does the model rely on the two inputs that also create the labels?

Same strict folds, same priors as the final model; the removed columns are set to a constant.

    python scripts/input_ablation.py        -> results/09_input_ablation.csv
"""
import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eval_utils as eu      # noqa: E402
import nested as N           # noqa: E402

warnings.filterwarnings("ignore")
CASES = {"all inputs": [], "without side-effect count": ["se_count"],
         "without side-effect count and habit-forming": ["se_count", "habit_forming"]}


def main():
    units = eu.build_units(eu.load_medicines("refined"))
    N.use_priors("ingredient_priors_llm.csv")
    spec = {"dosage": True, "ingredients": True, "priors": True}
    runs = []
    for name, drop in CASES.items():
        u = units.copy()
        for column in drop:
            u[column] = 0
        runs.append(eu.run_lgbm(u, spec, eu.LGBM_FINAL, label=name))
    cols = ["prof_macro_f1", "med_acc", "prof_recall_critical", "prof_precision_critical"]
    res = pd.concat(runs).groupby("variant", sort=False)[cols].mean().round(3)
    res.to_csv(ROOT / "results" / "09_input_ablation.csv")
    print(res.to_string())


if __name__ == "__main__":
    main()
