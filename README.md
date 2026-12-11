# ADR Severity v2

Predicts whether a medicine's side effects are **Mild**, **Moderate** or **Critical**, shows similar drug profiles, and writes a short explanation grounded in them. Version 2 of an M.Tech project (Department of Computer Science and Engineering, Vishnu Women's University, 2026-27).

> Research prototype. The labels come from a keyword rule over listed side effects, not from clinical assessment. It is not a medical device.

## Why version 2

Version 1 reported about 96% accuracy. That figure was measured on a random split in which 99.6% of the test medicines had an identical twin in the training data: the 248,218 medicines are only **3,788 distinct profiles** (same uses, side-effect list, classes and habit-forming status), each sold under many brand names. On medicines the model had not seen, accuracy was far lower. Version 2 evaluates only on unseen drugs and adds new information to improve on that honestly.

## What changed

1. **Strict evaluation.** Whole groups never cross a train/test split. The strict split keeps both profiles and active-ingredient combinations apart (2,596 groups). Metrics are macro-F1 and per-class recall, because Mild is 57% of medicines.
2. **Ingredients and dosage form.** Every medicine is linked to its active ingredients (99.7% coverage) and its dosage form is parsed from the name.
3. **Label audit.** The original rule matched keywords as plain substrings, so *heartburn*, *upper respiratory tract infection* and lab changes such as *increased liver enzymes* were labelled Critical. 82% of Critical labels came only from such matches. The refined rule applies the same keyword lists per side-effect item and moves Critical from 26.8% to 4.7% of medicines (22% of labels change, only downward). SIDER, an independent source, agrees better with the refined labels (AUC 0.607 to 0.679, 95% interval for the gain +0.030 to +0.103). openFDA label text is neutral.
4. **External side-effect priors** from openFDA labels and SIDER, built without using this project's labels.
5. **Regularised model.** The first project's settings reached 99.6% training accuracy. Regularised LightGBM generalises better.
6. **Profile-level retrieval.** Similar cases come from the 3,788 profiles. The query never contains the predicted severity, and brand names and labels are not embedded.

## Results

Strict split (unseen profile and unseen ingredient combination), refined labels, 5 folds x 3 seeds, one LightGBM configuration throughout. Recall and precision are per profile.

| Model | Macro-F1 | Accuracy | Critical recall | Critical precision |
|---|---|---|---|---|
| Rule on habit-forming and side-effect count only (no learning) | 0.460 | 0.713 | 0.00 | n/a |
| Baseline features | 0.645 | 0.727 | 0.57 | 0.35 |
| + dosage form + ingredients | 0.663 | 0.783 | 0.56 | 0.36 |
| **+ external priors (final)** | **0.687** | **0.795** | 0.52 | 0.45 |

Training accuracy of the final model is about 92%, so a gap to test accuracy remains. The Critical threshold trades recall against precision (out-of-fold, final model):

| Decision rule | Critical recall | Critical precision | Profiles flagged | Macro-F1 |
|---|---|---|---|---|
| Most likely class | 0.52 | 0.44 | 8.2% | 0.687 |
| P(Critical) >= 0.50 | 0.49 | 0.49 | 6.9% | 0.692 |
| P(Critical) >= 0.30 | 0.62 | 0.36 | 12.3% | 0.669 |
| P(Critical) >= 0.20 | 0.70 | 0.28 | 17.8% | 0.639 |

The app offers **Standard** (0.50) and **High sensitivity** (0.30).

## Data

All sources are public; check each licence before commercial use.

| Source | Use |
|---|---|
| 250K Medicines (Kaggle, `shudhanshusingh`) | 248,218 medicines with uses, side effects, classes; severity labels derived by rule |
| A-Z Indian Medicines (Kaggle, `shudhanshusingh`) | Active ingredients for 98.8% of medicines |
| openFDA drug labels | Adverse-reaction and boxed-warning text for ingredient priors |
| SIDER 4.1 | Side-effect terms for ingredient priors and label validation |
| Indian medicine data (Kaggle, `mohneesh7`) | Audited; small overlap, not used by the model |

`python scripts/download_data.py` fetches the external data into `data/external/` (add `--skip-openfda` to skip the 1.8 GB label files), then `python scripts/extract_openfda_labels.py` builds the compact label extract. `data/processed/medicine_clean.csv` is the cleaned medicine table produced by the first project's notebooks.

## Run the app

```bash
pip install -r requirements.txt
cp .env.example .env            # optional: add GROQ_API for written explanations
streamlit run app/app.py
```

The prediction and similar cases work without any key. The written explanation needs a Groq API key (`GROQ_API` environment variable, or the sidebar field). Without it the app says so and everything else still works. The saved models in `models/` are included.

## Reproduce

Run the notebooks in order from the `notebooks/` folder:

| Notebook | Purpose |
|---|---|
| 01_data_audit | Inventory and audit of every data source |
| 02_ingredient_mapping | Medicine to ingredient mapping and compositions |
| 03_label_validation | Label audit, refined rule, external priors, SIDER/openFDA check |
| 04_grouped_evaluation | Strict grouped evaluation, dosage form and ingredient features |
| 05_rule_aware_model | Rule-aware comparison, tuning, final model, operating points |

Shared code is in `src/`: `labels.py` (original and refined rule), `ingredients.py`, `priors.py`, `eval_utils.py` (groups, folds, features, metrics), `rule_aware.py`, `final_model.py`, `retrieval.py`, `explain.py`.

## Limitations

- Labels are rule-derived. The refined rule fixes false matches but still treats a few borderline items (adrenal insufficiency, heart-rate and liver or kidney lab changes) as Moderate; a pharmacist should confirm these.
- Critical is rare (267 profiles). Critical precision is about 0.45 at the default threshold, so more than half of Critical flags are false alarms there.
- External evidence covers 90.3% of medicines partly and 77.4% fully. Many Indian drugs have no US label.
- Predictions are most reliable when the active ingredients are supplied.
- One source country and one dataset; thresholds are read from out-of-fold predictions, so the operating-point table describes a trade-off rather than a separate test.

## Base paper

A. M. Mostafa et al., "Innovative Tailored Semantic Embedding and Machine Learning for Precise Prediction of Drug-Drug Interaction Seriousness," *IEEE Access*, vol. 13, pp. 49249-49270, 2025. DOI 10.1109/ACCESS.2025.3552239. It classifies interactions as serious or non-serious (binary); this project predicts three severity levels, adds ingredient and external-evidence features, and adds retrieval and explanation. Secondary reference: Wan et al., DeepADR, *Briefings in Bioinformatics* 26(6), bbaf695, 2025.
