"""The severity labelling rule used to build the dataset (copied from the original EDA notebook).

CRITICAL : the side-effect text contains any critical keyword.
MODERATE : otherwise, the drug is habit-forming, or has 10+ side effects, or the text contains a moderate keyword.
MILD     : everything else.
"""
import re

CRITICAL_KEYWORDS = [
    "cardiac", "heart", "liver", "hepatic", "kidney", "renal",
    "fatal", "death", "coma", "stroke", "seizure", "convulsion",
    "anaphylaxis", "anaphylactic", "respiratory", "paralysis",
    "hemorrhage", "bleeding", "toxic", "failure", "necrosis",
    "agranulocytosis", "thrombosis", "sepsis", "shock",
    "arrhythmia", "fibrillation", "infarction", "embolism",
    "pancreatitis", "jaundice", "encephalopathy",
]

MODERATE_KEYWORDS = [
    "allergic reaction", "swelling", "oedema", "edema",
    "depression", "anxiety", "hallucination", "psychosis",
    "inflammation", "infection", "fever", "hypertension",
    "hypotension", "tachycardia", "bradycardia", "palpitation",
    "muscle cramp", "tremor", "peripheral neuropathy",
]

_CRIT = re.compile("|".join(re.escape(k) for k in CRITICAL_KEYWORDS))
_MOD = re.compile("|".join(re.escape(k) for k in MODERATE_KEYWORDS))


def has_critical(text) -> bool:
    return bool(_CRIT.search(str(text).lower()))


def has_moderate(text) -> bool:
    return bool(_MOD.search(str(text).lower()))


def keywords_in(text, keywords):
    """Which of `keywords` occur in `text` (substring match, as in the labelling rule)."""
    t = str(text).lower()
    return [k for k in keywords if k in t]


def severity(side_effects, habit_forming, se_count) -> int:
    """0 = MILD, 1 = MODERATE, 2 = CRITICAL."""
    if has_critical(side_effects):
        return 2
    if int(habit_forming) == 1 or int(se_count) >= 10 or has_moderate(side_effects):
        return 1
    return 0


# ----------------------------------------------------------------------------------------
# Refined rule (v2): same keyword lists, matched per side-effect item with benign look-alikes handled.
# The original substring rule labels "heartburn", "upper respiratory tract infection" and lab-value changes
# such as "increased liver enzymes" as CRITICAL, and "adrenal" matches "renal". 82% of CRITICAL labels came
# only from such matches (see notebook 03).
# ----------------------------------------------------------------------------------------
_CRIT_WORD = re.compile("(?:" + "|".join(re.escape(k) for k in CRITICAL_KEYWORDS) + ")")   # substring, as in the original rule

# Words that contain a critical keyword by accident: "adrenal" has "renal", "phototoxicity" is a skin reaction
_MASK = re.compile(r"adrenal|phototoxic\w*")

# Not an event of concern at all
_DROP = re.compile(r"\bheartburn\b")

# Matches a critical keyword but describes a sign, lab value or minor illness: counted as MODERATE instead
_DEMOTE = re.compile("|".join([
    r"\badrenal\b",                                   # adrenal insufficiency / suppression: significant, not life-threatening by default
    r"\b(?:increased|slow|fast|decreased|reduced|abnormal)\s+heart\s*rate\b",
    r"\b(?:increased|abnormal|elevated)\s+(?:liver|renal|kidney)\s+(?:enzymes?|function)(?:\s+tests?)?\b",
    r"\babnormal\s+liver\s+function\s+tests?\b",
    r"\brespiratory\s+tract\s+(?:infection|inflammation)\b",
    r"\bthickened\s+respiratory\s+tract\s+secretions\b",
    r"\bincreased\s+respiratory\s+rate\b",
]))


def split_items(text):
    """Split a side-effect string on commas that are not inside parentheses."""
    if not isinstance(text, str):
        return []
    return [s.strip() for s in re.split(r",\s*(?![^()]*\))", text) if s.strip()]


def classify_item(item: str) -> str:
    """'critical', 'moderate' or 'none' for a single side-effect item."""
    t = item.lower()
    if _DROP.search(t):
        return "none"
    if _DEMOTE.search(t):
        return "moderate"
    if _CRIT_WORD.search(_MASK.sub(" ", t)):
        return "critical"
    if _MOD.search(t):
        return "moderate"
    return "none"


def severity_refined(side_effects, habit_forming, se_count) -> int:
    """0 = MILD, 1 = MODERATE, 2 = CRITICAL, using the refined item-level rule."""
    classes = {classify_item(i) for i in split_items(side_effects)}
    if "critical" in classes:
        return 2
    if int(habit_forming) == 1 or int(se_count) >= 10 or "moderate" in classes:
        return 1
    return 0


def clean_for_critical(text):
    """Lower-case free text with the benign look-alikes of the refined rule removed."""
    t = str(text).lower()
    return _MASK.sub(" ", _DEMOTE.sub(" ", _DROP.sub(" ", t)))


def critical_keywords_in_text(text):
    """Critical keywords present in free text (e.g. a drug label), after removing benign look-alikes."""
    t = clean_for_critical(text)
    return [k for k in CRITICAL_KEYWORDS if k in t]
