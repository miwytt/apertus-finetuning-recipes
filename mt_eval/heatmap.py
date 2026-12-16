"""Heatmap of a BOUQuET dev summary (score.py's *.summary.jsonl): one panel per metric, darker = better.

Rows are the 19 non-English languages by FineTranslations resource band (columns: into / out of English),
then the 6 direct pairs (columns: left -> right / right -> left). Colour scales are fixed, so plots of
different models compare directly.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


BANDS = {
    "high": "deu_Latn fra_Latn pes_Arab cmn_Hans jpn_Jpan rus_Cyrl ell_Grek".split(),
    "mid": "ben_Beng tam_Taml srp_Cyrl isl_Latn kat_Geor mya_Mymr".split(),
    "low": "cym_Latn roh_Latn ckb_Arab amh_Ethi som_Latn zul_Latn".split(),
}
PAIRS = [("deu_Latn", "fra_Latn"), ("cmn_Hans", "jpn_Jpan"), ("deu_Latn", "roh_Latn"),
         ("rus_Cyrl", "srp_Cyrl"), ("ben_Beng", "tam_Taml"), ("amh_Ethi", "som_Latn")]
EN = "eng_Latn"
# metric: title, low end, high end, format; MetricX is an error, so its scale runs high -> low.
METRICS = {
    "chrf_pp": ("chrF++", 0, 70, "{:.0f}"),
    "metricx_error": ("MetricX-24 error (lower is better)", 25, 0, "{:.1f}"),
    "cometkiwi": ("COMET-Kiwi", 0.4, 0.9, "{:.2f}"),
    "language_match": ("Output in target language (%)", 0, 1, "{:.0%}"),
    "truncated": ("Stopped at the token limit (%)", 0.3, 0, "{:.0%}"),  # loops; scale saturates at 30%
}
BLUE = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def grid(directions):
    rows, cells = [], []
    for band, langs in BANDS.items():
        for lang in langs:
            rows.append(f"{lang}  ({band})")
            cells.append((f"{lang}->{EN}", f"{EN}->{lang}"))
    for left, right in PAIRS:
        rows.append(f"{left} / {right}")
        cells.append((f"{left}->{right}", f"{right}->{left}"))
    return rows, [[directions[d] for d in pair] for pair in cells]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path, help="Default: the summary's name with .heatmap.png")
    parser.add_argument("--title")
    args = parser.parse_args()
    lines = [json.loads(line) for line in args.summary.open()]
    rows, cells = grid({line["group"]: line for line in lines if line["group_by"] == "direction"})
    fig, axes = plt.subplots(1, len(METRICS), figsize=(20, 11), sharey=True)
    for ax, (metric, (title, low, high, fmt)) in zip(axes, METRICS.items()):
        values = np.array([[c[metric] for c in pair] for pair in cells], dtype=float)
        ax.imshow((values - low) / (high - low), cmap=BLUE, vmin=0, vmax=1, aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            dark = (value - low) / (high - low) > 0.55
            ax.text(j, i, fmt.format(value), ha="center", va="center", fontsize=8.5,
                    color="white" if dark else "#1a1a1a")
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.set_xticks([0, 1], ["xx → en\nleft → right", "en → xx\nright → left"], fontsize=8.5)
        ax.xaxis.tick_top()
        for boundary in np.cumsum([len(v) for v in BANDS.values()]) - 0.5:  # band and pair separators
            ax.axhline(boundary, color="white", linewidth=3)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks(range(len(rows)), rows, fontsize=8.5)
    fig.suptitle(args.title or args.summary.stem, x=0.01, ha="left", fontsize=13)
    fig.text(0.01, 0.01, "Darker = better on every panel. Fixed colour scales: chrF++ 0–70, MetricX 25–0, "
             "COMET-Kiwi 0.4–0.9, language match 0–100%, token limit 30–0%.", fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    output = args.output or args.summary.with_suffix(".heatmap.png")
    fig.savefig(output, dpi=150)
    print(output)


if __name__ == "__main__":
    main()
