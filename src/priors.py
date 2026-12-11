"""Ingredient side-effect priors built from independent external sources (openFDA labels, SIDER).

Nothing here uses this project's labels or folds, so the priors cannot leak the target.
Features per canonical ingredient:
  of_*      from openFDA adverse-reaction and boxed-warning text (share of labels, keyword counts, per-keyword rates)
  s_*       from SIDER preferred terms, classified with the refined item-level rule
"""
from pathlib import Path

import json

import numpy as np
import pandas as pd

import ingredients as I
import labels as L

ROOT = Path(__file__).resolve().parents[1]
EXT, PROC = ROOT / "data" / "external", ROOT / "data" / "processed"


def openfda_priors() -> pd.DataFrame:
    lab = pd.read_csv(EXT / "openfda_label_extract.csv.gz",
                      usecols=["generic_name", "substance_name", "adverse_reactions", "boxed_warning"])
    lab = lab[lab["adverse_reactions"].notna() | lab["boxed_warning"].notna()].reset_index(drop=True)

    def names(generic, substance):
        out = set()
        for v in (generic, substance):
            if isinstance(v, str):
                out |= {I.canonical(x) for x in v.split(";") if x.strip()}
        out.discard("")
        return out

    lab["names"] = [names(g, s) for g, s in zip(lab["generic_name"], lab["substance_name"])]
    text = (lab["adverse_reactions"].fillna("") + " " + lab["boxed_warning"].fillna("")).map(L.clean_for_critical)
    boxed_text = lab["boxed_warning"].fillna("").map(L.clean_for_critical)
    has_box = lab["boxed_warning"].notna()
    for k in L.CRITICAL_KEYWORDS:
        lab["kw_" + k] = text.str.contains(k, regex=False)
    lab["of_ar_crit"] = lab[["kw_" + k for k in L.CRITICAL_KEYWORDS]].sum(axis=1)
    lab["of_boxed"] = has_box
    lab["of_boxed_crit"] = [sum(k in t for k in L.CRITICAL_KEYWORDS) if b else np.nan
                            for t, b in zip(boxed_text, has_box)]
    lab["of_ar_mod"] = [sum(k in t for k in L.MODERATE_KEYWORDS) for t in lab["adverse_reactions"].fillna("").str.lower()]

    ex = lab.explode("names").rename(columns={"names": "ingredient"}).dropna(subset=["ingredient"])
    agg = ex.groupby("ingredient").agg(
        of_n_labels=("of_boxed", "size"), of_boxed_rate=("of_boxed", "mean"),
        of_boxed_crit=("of_boxed_crit", "mean"), of_ar_crit=("of_ar_crit", "mean"),
        of_ar_mod=("of_ar_mod", "mean"),
        **{"kw_" + k: ("kw_" + k, "mean") for k in L.CRITICAL_KEYWORDS})
    return agg


def sider_priors() -> pd.DataFrame:
    se = pd.read_csv(EXT / "sider_meddra_all_se.tsv.gz", sep="\t", header=None,
                     names=["stitch_flat", "stitch_stereo", "umls_label", "term_type", "umls_meddra", "side_effect"])
    nm = pd.read_csv(EXT / "sider_drug_names.tsv", sep="\t", header=None, names=["stitch_flat", "drug"])
    pt = se[se["term_type"] == "PT"].merge(nm, on="stitch_flat")[["drug", "side_effect"]].drop_duplicates()
    pt["cls"] = pt["side_effect"].map(L.classify_item)
    pt["ingredient"] = pt["drug"].map(I.canonical)
    s = pt.groupby("ingredient").agg(
        s_terms=("cls", "size"),
        s_crit=("cls", lambda x: (x == "critical").sum()),
        s_mod=("cls", lambda x: (x == "moderate").sum()))
    s["s_crit_share"] = s["s_crit"] / s["s_terms"]
    return s


def sider_freq_priors() -> pd.DataFrame:
    """How often each ingredient causes serious effects *commonly* (SIDER frequency file, placebo rows removed).

    The dataset lists a medicine's common side effects, so these ask the same question as the labels. "Common" means a
    reported lower-bound frequency of at least 1% (SIDER's own bound for the words "common" and "frequent").
    """
    freq = pd.read_csv(EXT / "sider_meddra_freq.tsv.gz", sep="\t", header=None,
                       names=["stitch_flat", "stitch_stereo", "umls_label", "placebo", "description", "low", "high",
                              "term_type", "umls_meddra", "side_effect"])
    freq = freq[(freq["term_type"] == "PT") & freq["placebo"].isna()]
    names = pd.read_csv(EXT / "sider_drug_names.tsv", sep="\t", header=None, names=["stitch_flat", "drug"])
    freq = freq.merge(names, on="stitch_flat")
    freq["ingredient"] = freq["drug"].map(I.canonical)
    pairs = freq.groupby(["ingredient", "side_effect"], as_index=False)["low"].max()
    pairs["cls"] = pairs["side_effect"].map(L.classify_item)
    crit, common = pairs["cls"] == "critical", pairs["low"] >= 0.01
    pairs = pairs.assign(
        common=common, common_crit=common & crit, common_mod=common & (pairs["cls"] == "moderate"),
        crit_over5=crit & (pairs["low"] >= 0.05), crit_freq=pairs["low"].where(crit, 0.0))
    out = pairs.groupby("ingredient").agg(
        sf_n_common=("common", "sum"), sf_common_crit=("common_crit", "sum"), sf_common_mod=("common_mod", "sum"),
        sf_crit_over5=("crit_over5", "sum"), sf_crit_maxfreq=("crit_freq", "max"))
    n = out["sf_n_common"].replace(0, np.nan)
    out["sf_common_crit_share"] = out["sf_common_crit"] / n
    out["sf_common_mod_share"] = out["sf_common_mod"] / n
    return out.astype(float)


def llm_priors() -> pd.DataFrame:
    """Priors from a language model's list of adverse effects per ingredient (scripts/generate_ingredient_effects.py).

    Each listed effect is classified with the same refined item-level rule used for the labels. The model never sees
    this project's labels, so these priors cannot leak the target.
    """
    path = EXT / "llm_ingredient_effects.jsonl"
    rows = []
    for line in path.open():
        rec = json.loads(line)
        effects = rec.get("effects") or []
        if not effects:
            continue
        classes = [L.classify_item(e) for e in effects]
        n, crit, mod = len(effects), classes.count("critical"), classes.count("moderate")
        rows.append({"ingredient": rec["canonical"], "llm_n": n, "llm_crit": crit, "llm_mod": mod,
                     "llm_crit_share": crit / n, "llm_mod_share": mod / n, "llm_any_crit": float(crit > 0)})
    return pd.DataFrame(rows).drop_duplicates("ingredient").set_index("ingredient")


def build_ingredient_priors(include_llm=False) -> pd.DataFrame:
    """Outer join of the openFDA and SIDER priors (and optionally the language-model priors), by canonical name."""
    table = openfda_priors().join(sider_priors(), how="outer")
    return table.join(llm_priors(), how="outer") if include_llm else table
