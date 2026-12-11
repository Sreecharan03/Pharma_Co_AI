"""Download the external data used by the notebooks into data/external/.

Kaggle datasets are fetched through the public download endpoint (no account needed at the time of writing; if
Kaggle starts requiring a login, download the two zips from the dataset pages and place them in data/external/).
Use --skip-openfda to skip the 1.8 GB openFDA label files.
"""
import argparse
import urllib.request
import zipfile
from pathlib import Path

EXT = Path(__file__).resolve().parents[1] / "data" / "external"
KAGGLE = {
    "shudhanshusingh/az-medicine-dataset-of-india": "shudhanshusingh_az-medicine-dataset-of-india",
    "mohneesh7/indian-medicine-data": "mohneesh7_indian-medicine-data",
}
SIDER = ["meddra_all_se.tsv.gz", "meddra_freq.tsv.gz", "meddra_all_indications.tsv.gz", "drug_names.tsv"]
OPENFDA = "https://download.open.fda.gov/drug/label/drug-label-{i:04d}-of-0014.json.zip"


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"have  {dest.name}")
        return
    print(f"fetch {url}")
    urllib.request.urlretrieve(url, dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-openfda", action="store_true")
    args = parser.parse_args()
    for slug, folder in KAGGLE.items():
        archive = EXT / f"{folder}.zip"
        fetch(f"https://www.kaggle.com/api/v1/datasets/download/{slug}", archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(EXT / folder)
    for name in SIDER:
        fetch(f"http://sideeffects.embl.de/media/download/{name}", EXT / (f"sider_{name}"))
    if not args.skip_openfda:
        for i in range(1, 15):
            fetch(OPENFDA.format(i=i), EXT / "openfda_label" / f"drug-label-{i:04d}-of-0014.json.zip")
    print("Done. Next: python scripts/extract_openfda_labels.py")


if __name__ == "__main__":
    main()
