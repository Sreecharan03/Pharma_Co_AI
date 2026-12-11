"""Train the calibrated model used by the app and save it to models/adr_severity_v3.joblib.

Needs data/processed/ (see the notebooks). Takes about 5 minutes on 4 CPU cores.

    python scripts/train_final_model.py
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eval_utils as eu      # noqa: E402
import final_model as fm     # noqa: E402

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    med = eu.load_medicines("refined")
    units = eu.build_units(med)
    model = fm.fit_calibrated(med, units)
    path = fm.save(model, ROOT / "models" / "adr_severity_v3.joblib")
    print(f"saved {path.relative_to(ROOT)}")
    for key in ("settings", "temperature", "screening_threshold", "n_features"):
        print(f"  {key}: {model.metadata[key]}")
