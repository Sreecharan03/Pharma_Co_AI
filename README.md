# ADR Severity v2

Predicts whether a medicine's side effects are **Mild**, **Moderate** or **Critical**, shows similar drug profiles, shows what influenced the prediction, and can write a short explanation. Version 2 of an M.Tech project (Department of Computer Science and Engineering, Vishnu Women's University, 2026-27).

> Research prototype. The labels come from a keyword rule over listed side effects, not from clinical assessment. It is not a medical device.

## Run the app

```bash
pip install -r requirements.txt
cp .env.example .env            # optional: add GROQ_API for written explanations
streamlit run app/app.py
python -m unittest discover tests      # smoke tests
```

The prediction, similar cases and "what influenced this" chart work without any key.

## Results

All scores are on drugs the model has not seen: no drug profile or ingredient combination appears in both training and test data (5 folds x 3 seeds). Settings, calibration and the Critical threshold are chosen inside each training set only. Scores are per drug profile.

| | Balanced mode | Screening mode |
|---|---|---|
| Accuracy | 0.785 | 0.638 |
| Macro-F1 | 0.680 | 0.565 |
| Mild precision / recall | 0.81 / 0.88 | 0.86 / 0.77 |
| Moderate precision / recall | 0.78 / 0.74 | 0.83 / 0.44 |
| **Critical precision / recall** | 0.56 / 0.37 | **0.19 / 0.845** |

Critical ROC-AUC 0.88, PR-AUC 0.45 (chance is 0.07).

- **Screening mode** (app default) catches most Critical drugs. About 1 in 5 of its Critical flags is correct, and it flags 32% of drugs. Use it to decide what a pharmacist should review.
- **Balanced mode** picks the most likely class. Its Critical flags are more often right, but it misses most Critical drugs.

Calibration lowered the error of the Critical probability from 0.043 to 0.021 (expected calibration error).

![Precision and recall](docs/figures/fig1_precision_recall.png)

## Why version 2

Version 1 reported about 96% accuracy on a random split in which 99.6% of test medicines had an identical twin in the training data: the 248,218 medicines are only **3,788 distinct profiles** sold under many brand names.

Version 1's labelling rule also matched keywords as plain substrings, so *heartburn* counted as Critical because it contains "heart". 82% of Critical labels came only from such matches. The corrected rule moves Critical from 26.8% to 4.7% of medicines. SIDER, an independent source, agrees better with the corrected labels (AUC 0.61 to 0.68).

## What was tried

| Idea | Effect (macro-F1 unless stated) | Kept |
|---|---|---|
| Dosage form and active ingredients | 0.645 to 0.663 | yes |
| Side-effect evidence from openFDA labels and SIDER | 0.663 to 0.687 | yes |
| Side-effect lists from a language model | 0.687 to 0.694 | yes, very small gain |
| How often each effect occurs (SIDER frequencies) | Critical precision at recall 0.80: 0.228 to 0.232 | no |

## How much depends on two inputs

Side-effect count and habit-forming status also help create the labels (`results/09_input_ablation.csv`):

| Inputs | Macro-F1 | Accuracy (medicines) | Critical recall | Critical precision |
|---|---|---|---|---|
| All inputs | 0.694 | 0.807 | 0.515 | 0.470 |
| Without side-effect count | 0.606 | 0.723 | 0.420 | 0.352 |
| Without side-effect count and habit-forming | 0.599 | 0.708 | 0.412 | 0.345 |

## Limitations

- **Labels are rule-derived** and have not been checked by a clinician. A blinded review sheet is ready in `docs/review/`.
- **Critical precision is low** in screening mode. Only 267 profiles are Critical, half of them contain only ingredients never seen in training, and drugs with identical ingredients often list different side effects (voting among them gives only 0.64 precision and recall).
- **Needs the side-effect count**, which may be unknown for a truly new drug.
- Kidney (60%) and breathing (61%) effects are caught less often than bleeding (94%).
- One dataset, from one country. No external test set.
- The accuracy of the written explanation has not been evaluated.

## Data

All sources are public; check each licence before commercial use.

| Source | Use |
|---|---|
| 250K Medicines (Kaggle, `shudhanshusingh`) | 248,218 medicines with uses, side effects, classes |
| A-Z Indian Medicines (Kaggle, `shudhanshusingh`) | Active ingredients for 98.8% of medicines |
| openFDA drug labels | Adverse-reaction and boxed-warning text |
| SIDER 4.1 | Side-effect terms and frequencies |
| Language model (`openai/gpt-oss-120b` via Groq) | Side-effect list per ingredient |

`python scripts/download_data.py` fetches the external data (add `--skip-openfda` to skip 1.8 GB), then `python scripts/extract_openfda_labels.py`. `data/processed/medicine_clean.csv` comes from the first project's notebooks.

## Reproduce

Notebooks, run in order from `notebooks/`:

| Notebook | Purpose |
|---|---|
| 01_data_audit | Audit of every data source |
| 02_ingredient_mapping | Medicine to ingredient mapping |
| 03_label_validation | Label audit, corrected rule, external evidence |
| 04_grouped_evaluation | Evaluation on unseen drugs, new features |
| 05_rule_aware_model | Model comparison and tuning |
| 06_llm_priors | Language-model evidence |
| 07_nested_evaluation | Nested evaluation, calibration, recall targets |
| 08_e1_sider_frequency | Frequency evidence (rejected) |

Then:

```bash
python scripts/train_final_model.py     # models/adr_severity_v3.joblib (15 minutes or more)
python scripts/summary_metrics.py       # results/13_final_metrics.csv
python scripts/input_ablation.py        # results/09_input_ablation.csv
python scripts/evaluate_retrieval.py    # results/10_retrieval.csv
python scripts/error_analysis.py        # results/12_*.csv
python scripts/make_figures.py          # docs/figures/
```

## Similar-case search

Over all 3,788 profiles, the three profiles shown share an ingredient with the query 56% of the time (random: 0.5%) and have the same severity 61% of the time (random: 44%). For Critical queries the severity match is 32% (random: 7%).

## Base paper

A. M. Mostafa et al., "Innovative Tailored Semantic Embedding and Machine Learning for Precise Prediction of Drug-Drug Interaction Seriousness," *IEEE Access*, vol. 13, pp. 49249-49270, 2025. DOI 10.1109/ACCESS.2025.3552239. It classifies interactions as serious or non-serious; this project predicts three severity levels, adds ingredient and external-evidence features, and adds retrieval and explanation. Secondary reference: Wan et al., DeepADR, *Briefings in Bioinformatics* 26(6), bbaf695, 2025.
