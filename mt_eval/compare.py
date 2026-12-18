"""Compare BOUQuET dev summaries (score.py's *.summary.jsonl) of several models against a baseline.

Every number is a mean over directions, each direction weighted equally (chrF++ is corpus-level per direction).
Writes comparison.csv (absolute and delta_* per block and model), comparison.txt (Markdown) and comparison.tex
(ACL-style booktabs tables). Usage: python mt_eval/compare.py <results dir> baseline model1 model2 ...
"""

import csv
import json
import statistics
import sys
from pathlib import Path

EN = "eng_Latn"
BANDS = {"high": "deu_Latn fra_Latn pes_Arab cmn_Hans jpn_Jpan rus_Cyrl ell_Grek".split(),
         "mid": "ben_Beng tam_Taml srp_Cyrl isl_Latn kat_Geor mya_Mymr".split(),
         "low": "cym_Latn roh_Latn ckb_Arab amh_Ethi som_Latn zul_Latn".split()}
BLOCKS = {  # name: (title, which directions)
    "out_of_english": ("English → xx (19 directions)", lambda d: d.startswith(EN + "->")),
    "into_english": ("xx → English (19 directions)", lambda d: d.endswith("->" + EN)),
    "non_english": ("Non-English pairs (12 directions)", lambda d: EN not in d),
}
for band, langs in BANDS.items():
    BLOCKS[f"out_of_english_{band}"] = (None, lambda d, s=set(langs): d.startswith(EN) and d.split("->")[1] in s)
    BLOCKS[f"into_english_{band}"] = (None, lambda d, s=set(langs): d.endswith(EN) and d.split("->")[0] in s)
# metric: header, digits, scale, higher is better
COLS = {"chrf_pp": ("chrF++", 1, 1, True), "metricx_error": ("MetricX$\\downarrow$", 2, 1, False),
        "cometkiwi": ("Kiwi", 3, 1, True), "language_match": ("Lang.\\,\\%", 1, 100, True),
        "truncated": ("Limit\\,\\%$\\downarrow$", 1, 100, False)}
NOTE = ("BOUQuET dev (504 sentences per direction), greedy decoding, at most 1,024 new tokens. Scores are averaged over "
        "the directions of each block, each direction weighted equally (chrF++ is corpus-level per direction).")


def load(directory, models):
    out = {}
    for m in models:
        rows = [json.loads(line) for line in open(directory / f"{m}.summary.jsonl")]
        out[m] = {r["group"]: r for r in rows if r["group_by"] == "direction"}
    return out


def table(scores, models):
    rows = []
    for block, (_, member) in BLOCKS.items():
        base = None
        for m in models:
            directions = [d for d in scores[m] if member(d)]
            values = {k: statistics.mean(scores[m][d][k] for d in directions) for k in COLS}
            base = base or values
            rows.append({"block": block, "model": m, "directions": len(directions),
                         **{k: round(v, 4) for k, v in values.items()},
                         **{f"delta_{k}": round(values[k] - base[k], 4) for k in COLS}})
    return rows


def shown(r, k):
    _, digits, scale, _ = COLS[k]
    return round(r[k] * scale, digits)


def num(value, digits, sign=False):
    return (f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}").replace("-", "$-$")


def markdown(rows, models):
    get = {(r["block"], r["model"]): r for r in rows}
    out = ["# BOUQuET dev v3: fine-tuned MT SFT mixes against the baseline", "", NOTE,
           "Mix rows give the change from the baseline (token-limit share absolute), sorted by MetricX error.",
           "COMET-Kiwi is reference-free and scores copies of the source fairly high, so it understates copying.", ""]
    for block, (title, _) in BLOCKS.items():
        if not title:
            continue
        b = get[block, models[0]]
        out += [f"## {title}", "", "| Mix | chrF++ | MetricX | COMET-Kiwi | Right language | Token limit |",
                "|---|---:|---:|---:|---:|---:|",
                f"| {models[0]} | {b['chrf_pp']:.1f} | {b['metricx_error']:.2f} | {b['cometkiwi']:.3f} | "
                f"{b['language_match']:.1%} | {b['truncated']:.1%} |"]
        for r in sorted((get[block, m] for m in models[1:]), key=lambda r: r["metricx_error"]):
            out.append(f"| {r['model']} | {r['delta_chrf_pp']:+.1f} | {r['delta_metricx_error']:+.2f} | "
                       f"{r['delta_cometkiwi']:+.3f} | {r['delta_language_match'] * 100:+.1f} pt | {r['truncated']:.1%} |")
        out.append("")
    for side, title in (("out_of_english", "English → xx"), ("into_english", "xx → English")):
        out += [f"## {title} by resource band of the non-English language (absolute)", "",
                "| Mix | MetricX high | MetricX mid | MetricX low | chrF++ low | Right language low |",
                "|---|---:|---:|---:|---:|---:|"]
        for m in models:
            g = lambda band: get[f"{side}_{band}", m]
            out.append(f"| {m} | {g('high')['metricx_error']:.2f} | {g('mid')['metricx_error']:.2f} | "
                       f"{g('low')['metricx_error']:.2f} | {g('low')['chrf_pp']:.1f} | {g('low')['language_match']:.0%} |")
        out.append("")
    return "\n".join(out)


def latex_blocks(rows, models, delta):
    get = {(r["block"], r["model"]): r for r in rows}
    candidates = models[1:] if delta else models
    out = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{6pt}",
           r"\begin{tabular}{l" + "r" * len(COLS) + "}", r"\toprule",
           "Mix & " + " & ".join(c[0] for c in COLS.values()) + r" \\", r"\midrule"]
    for i, (block, (title, _)) in enumerate((b, t) for b, t in BLOCKS.items() if t[0]):
        if i:
            out.append(r"\midrule")
        title = title.replace("→", "$\\rightarrow$")
        out.append(rf"\multicolumn{{{len(COLS) + 1}}}{{l}}{{\textit{{{title}}}}} \\")
        best = {k: (max if c[3] else min)(shown(get[block, m], k) for m in candidates) for k, c in COLS.items()}
        for m in models:
            r, cells = get[block, m], []
            for k, (_, digits, scale, _) in COLS.items():
                change = delta and m != models[0] and k != "truncated"
                cell = num((r[f"delta_{k}"] if change else r[k]) * scale, digits, sign=change)
                cells.append(rf"\textbf{{{cell}}}" if m in candidates and shown(r, k) == best[k] else cell)
            out.append(("Baseline" if m == models[0] else m) + " & " + " & ".join(cells) + r" \\")
            if m == models[0]:
                out.append(r"\cmidrule(lr){1-" + str(len(COLS) + 1) + "}")
    caption = (NOTE + (" Baseline rows give absolute scores; mix rows give the change from the baseline, except the share "
                       "of outputs stopped at the token limit (absolute). Best mix per column and block in bold."
                       if delta else " Best system per column and block in bold, baseline included.")
               + " Lang.: output in the target language according to GlotLID. Limit: outputs stopped at the token limit. "
                 "Kiwi: COMET-Kiwi, which is reference-free and scores copies of the source fairly high.")
    label = "tab:bouquet-mixes-delta" if delta else "tab:bouquet-mixes-avg"
    return out + [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table*}"]


BAND_METRICS = {  # metric: caption name, label suffix
    "metricx_error": ("MetricX-24 error (lower is better)", "metricx"),
    "chrf_pp": ("chrF++ (higher is better)", "chrf"),
    "language_match": ("Share of outputs in the target language according to GlotLID, in \\% (higher is better)", "lid"),
    "truncated": ("Share of outputs stopped at the 1,024-token limit, in \\% (lower is better)", "limit"),
}


def latex_bands(rows, models, metric):
    get = {(r["block"], r["model"]): r for r in rows}
    _, digits, scale, higher = COLS[metric]
    name, suffix = BAND_METRICS[metric]
    blocks = [f"{side}_{band}" for side in ("out_of_english", "into_english") for band in BANDS]
    best = {b: (max if higher else min)(shown(get[b, m], metric) for m in models[1:]) for b in blocks}
    out = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
           r"\begin{tabular}{lrrrrrr}", r"\toprule",
           r" & \multicolumn{3}{c}{English $\rightarrow$ xx} & \multicolumn{3}{c}{xx $\rightarrow$ English} \\",
           r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}", r"Mix & High & Mid & Low & High & Mid & Low \\", r"\midrule"]
    for m in models:
        cells = []
        for b in blocks:
            v = shown(get[b, m], metric)
            cells.append(rf"\textbf{{{v:.{digits}f}}}" if m != models[0] and v == best[b] else f"{v:.{digits}f}")
        out.append(("Baseline" if m == models[0] else m) + " & " + " & ".join(cells) + r" \\")
        if m == models[0]:
            out.append(r"\midrule")
    return out + [r"\bottomrule", r"\end{tabular}",
                  rf"\caption{{{name} by FineTranslations resource band of the non-English language, averaged "
                  r"equally over the 7 high, 6 mid and 6 low-resource directions. Best mix per column in bold.}",
                  rf"\label{{tab:bouquet-bands-{suffix}}}", r"\end{table}"]


def main():
    directory, models = Path(sys.argv[1]), sys.argv[2:]
    rows = table(load(directory, models), models)
    assert [r["directions"] for r in rows[::len(models)][:3]] == [19, 19, 12], "unexpected direction counts"
    with open(directory / "comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory / "comparison.txt").write_text(markdown(rows, models) + "\n")
    tex = ["% ACL-style tables generated by mt_eval/compare.py. Needs \\usepackage{booktabs}.", ""]
    tex += latex_blocks(rows, models, delta=True) + [""] + latex_blocks(rows, models, delta=False) + [""]
    for metric in BAND_METRICS:
        tex += latex_bands(rows, models, metric) + [""]
    (directory / "comparison.tex").write_text("\n".join(tex))


if __name__ == "__main__":
    main()
