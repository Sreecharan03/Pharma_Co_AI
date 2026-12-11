"""Report figures, drawn only from files in results/.

    python scripts/make_figures.py        -> docs/figures/*.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402
import pandas as pd                  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap      # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve    # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "docs" / "figures"
sys.path.insert(0, str(ROOT / "src"))
import nested as N                   # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False})

oof = pd.read_csv(RES / "07_nested_oof.csv.gz")
folds = pd.read_csv(RES / "07_nested_folds.csv")
choices = pd.read_csv(RES / "07_nested_choices.csv").set_index(["seed", "fold"])
y, w = (oof["label"] == 2).values, oof["w_prof"].values
CAL = oof[["cal_MILD", "cal_MODERATE", "cal_CRITICAL"]].values
mean = folds.groupby(["setup", "rule"])[["prof_recall_critical", "prof_precision_critical", "flagged_critical"]].mean()


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def precision_recall():
    precision, recall, _ = precision_recall_curve(y, CAL[:, 2], sample_weight=w)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(recall[:-1], precision[:-1], color=BLUE, lw=2)   # the last point is a drawing convention
    base = np.average(y, weights=w)
    ax.axhline(base, color=MUTED, lw=1, ls="--")
    ax.annotate(f"chance ({base:.2f})", (0.02, base + 0.015), color=MUTED)
    for rule, label, offset in (("argmax", "Balanced", (10, 8)), ("recall target 0.80", "Screening", (-30, 22))):
        r, p = mean.loc[("nested, calibrated", rule)][["prof_recall_critical", "prof_precision_critical"]]
        ax.plot(r, p, "o", ms=9, color=ORANGE, mec="white", mew=2)
        ax.annotate(f"{label}\nrecall {r:.2f}, precision {p:.2f}", (r, p), textcoords="offset points", xytext=offset)
    ax.set(xlabel="Critical recall", ylabel="Critical precision", xlim=(0, 1), ylim=(0, 1),
           title="Precision and recall for Critical (unseen drugs)")
    save(fig, "fig1_precision_recall.png")


def calibration():
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="perfect")
    edges = np.array([0, .05, .1, .2, .3, .45, .6, .8, 1.0001])
    for column, label, color in (("old_CRITICAL", "before calibration", ORANGE), ("cal_CRITICAL", "after calibration", BLUE)):
        p = oof[column].values
        points = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (p >= lo) & (p < hi)
            if m.sum() >= 30:
                points.append((np.average(p[m], weights=w[m]), np.average(y[m], weights=w[m])))
        ax.plot(*zip(*points), "o-", color=color, lw=2, ms=6, label=label)
    ax.set(xlabel="Predicted probability of Critical", ylabel="Share that really are Critical", xlim=(0, 1), ylim=(0, 1),
           title="Calibration of the Critical probability")
    ax.legend(loc="upper left")
    save(fig, "fig2_calibration.png")


def tradeoff():
    targets = ["recall target 0.60", "recall target 0.70", "recall target 0.80", "recall target 0.90"]
    t = mean.loc["nested, calibrated"].loc[targets]
    x = [0.6, 0.7, 0.8, 0.9]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for column, label, color in (("prof_recall_critical", "Critical recall", BLUE),
                                 ("prof_precision_critical", "Critical precision", ORANGE),
                                 ("flagged_critical", "share of drugs flagged", AQUA)):
        ax.plot(x, t[column], "o-", color=color, lw=2, ms=7, label=label)
        for xi, v in zip(x, t[column]):
            dy = -15 if column == "flagged_critical" and xi < 0.75 else 8
            ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(0, dy), ha="center", color=MUTED, fontsize=9)
    ax.set(xlabel="Recall target set during training", ylabel="Measured on unseen drugs", xticks=x, ylim=(0, 1.08),
           title="What a higher recall target costs")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    save(fig, "fig3_tradeoff.png")


def by_effect():
    d = pd.read_csv(RES / "12_recall_by_effect.csv").sort_values("recall")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    labels = [f"{e}  ({s:.0%} of Critical)" for e, s in zip(d["effect"], d["share of Critical drugs"])]
    ax.barh(labels, d["recall"], color=BLUE, height=0.65)
    for i, v in enumerate(d["recall"]):
        ax.text(v + 0.01, i, f"{v:.0%}", va="center", color=INK, fontsize=9)
    ax.set(xlim=(0, 1.1), xlabel="Share caught in screening mode", title="Recall by kind of serious effect")
    ax.grid(axis="y", visible=False)
    save(fig, "fig4_recall_by_effect.png")


def confusion():
    thr = np.array([choices.loc[(s, f), "threshold 0.80"] for s, f in zip(oof["seed"], oof["fold"])])
    screening = np.where(CAL[:, 1] >= CAL[:, 0], 1, 0)
    screening[CAL[:, 2] >= thr] = 2
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", BLUE])
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
    names = ["Mild", "Moderate", "Critical"]
    for ax, pred, title in zip(axes, (CAL.argmax(1), screening), ("Balanced mode", "Screening mode")):
        m = confusion_matrix(oof["label"], pred, sample_weight=w, normalize="true")
        ax.imshow(m, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{m[i, j]:.0%}", ha="center", va="center", color="white" if m[i, j] > 0.6 else INK)
        ax.set(xticks=range(3), yticks=range(3), xticklabels=names, yticklabels=names, xlabel="Predicted",
               ylabel="True label", title=title)
        ax.grid(False)
    fig.tight_layout()
    save(fig, "fig5_confusion.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    precision_recall()
    calibration()
    tradeoff()
    by_effect()
    confusion()
