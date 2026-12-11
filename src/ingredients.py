"""Ingredient-name cleaning shared by the notebooks (moved out of notebook 02).

`canonical(name)` strips strengths/salt words and maps international names to the US names used by
openFDA and SIDER, so ingredients can be joined to external label text.
"""
import re

SALTS = {
    "hydrochloride", "hcl", "dihydrochloride", "hydrobromide", "sodium", "potassium", "calcium", "magnesium",
    "sulphate", "sulfate", "phosphate", "acetate", "citrate", "tartrate", "maleate", "fumarate", "succinate",
    "mesylate", "besylate", "besilate", "tosylate", "nitrate", "bromide", "chloride", "dihydrate", "trihydrate",
    "monohydrate", "hydrate", "anhydrous", "proxetil", "axetil", "medoxomil", "pivoxil", "hemihydrate", "oxalate",
}

SYNONYMS = {
    "paracetamol": "acetaminophen", "amoxycillin": "amoxicillin", "tazobactum": "tazobactam",
    "salbutamol": "albuterol", "adrenaline": "epinephrine", "noradrenaline": "norepinephrine",
    "lignocaine": "lidocaine", "frusemide": "furosemide", "pethidine": "meperidine",
    "glibenclamide": "glyburide", "rifampicin": "rifampin", "thyroxine": "levothyroxine",
    "ciclosporin": "cyclosporine", "glyceryl trinitrate": "nitroglycerin",
    "sulphamethoxazole": "sulfamethoxazole", "isoprenaline": "isoproterenol",
    "hyoscine": "scopolamine", "benzylpenicillin": "penicillin g",
    "acetylsalicylic acid": "aspirin", "cetrizine": "cetirizine",
    "oestradiol": "estradiol", "ethinyloestradiol": "ethinyl estradiol",
    "clavulanic acid": "clavulanate",
    "levosalbutamol": "levalbuterol", "beclometasone": "beclomethasone", "cefalexin": "cephalexin",
    "vitamin b6": "pyridoxine", "ursodeoxycholic acid": "ursodiol",
}


def strip_forms(name):
    """Lower-case, drop punctuation and trailing salt/form words ('levocetirizine dihydrochloride' -> 'levocetirizine')."""
    tokens = re.sub(r"[^a-z0-9 \-]", " ", str(name).lower()).split()
    while len(tokens) > 1 and tokens[-1] in SALTS:
        tokens.pop()
    return " ".join(tokens)


def canonical(name):
    cleaned = strip_forms(name)
    return SYNONYMS.get(cleaned, cleaned)
