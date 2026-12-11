"""Extract the fields we need from the openFDA drug-label bulk files into one compact CSV.

Input : data/external/openfda_label/drug-label-*.zip  (see scripts/download_data.py)
Output: data/external/openfda_label_extract.csv.gz
"""
import csv
import glob
import gzip
import json
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external" / "openfda_label_extract.csv.gz"
COLUMNS = ["set_id", "effective_time", "generic_name", "substance_name", "brand_name", "route", "product_type",
           "indications_and_usage", "adverse_reactions", "boxed_warning", "warnings"]
MAX_CHARS = {"indications_and_usage": 3000, "adverse_reactions": 8000, "boxed_warning": 3000, "warnings": 1500}


def main():
    t0, n = time.time(), 0
    with gzip.open(OUT, "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for archive in sorted(glob.glob(str(ROOT / "data" / "external" / "openfda_label" / "drug-label-*.zip"))):
            with zipfile.ZipFile(archive) as z:
                results = json.load(z.open(z.namelist()[0]))["results"]
            for r in results:
                o = r.get("openfda", {})
                row = [r.get("set_id"), r.get("effective_time"), "; ".join(o.get("generic_name", [])),
                       "; ".join(o.get("substance_name", [])), "; ".join(o.get("brand_name", [])),
                       "; ".join(o.get("route", [])), "; ".join(o.get("product_type", []))]
                for col in COLUMNS[7:]:
                    value = r.get(col)
                    row.append(" ".join(value)[:MAX_CHARS[col]] if isinstance(value, list) else "")
                writer.writerow(row)
                n += 1
            print(f"{Path(archive).name}: {n:,} labels ({time.time() - t0:.0f}s)", flush=True)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
