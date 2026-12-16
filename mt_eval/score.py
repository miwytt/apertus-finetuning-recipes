"""Score BOUQuET translations with the reward scorers of swiss-ai/rl-infra (branch grpo_mt), word alignment excluded.

Every metric is computed on every output; the GlotLID language check is reported as its own column instead of
gating the others (rl-infra's reward gives -25 to a wrong-language output and skips the rest).

- chrF++: SacreBLEU, char_order=6, word_order=2, beta=2 (rl-infra's settings); corpus-level per direction.
- MetricX-24 hybrid XXL, reference-based: rl-infra's MetricXReward; reported as the error (0-25, lower is better).
- COMET-Kiwi (wmt22-cometkiwi-da), reference-free: rl-infra's CometKiwiReward in its own Python 3.12 environment.
- Language: GlotLID's top label is one of the target's labels (rl-infra's detector_labels).

Runs in rl-infra's scorer environment (backends/nemo-rl/mt/requirements-scorer.txt), with
--rl-infra pointing to a checkout at the pinned commit.
"""

import argparse
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


RL_INFRA_COMMIT = "1841b4b2fca3029280580e4041d388c716da5d2d"
CHRF = dict(char_order=6, word_order=2, beta=2, lowercase=False, whitespace=False, eps_smoothing=False)
GROUPS = ["direction", "direction_group", "tgt_ft_resourcedness"]


def scorers(args):
    sys.path.insert(0, str(args.rl_infra / "backends/nemo-rl/mt"))
    from mt_reward.languages import detector_labels

    config = {
        "walar_dir": str(args.walar),
        "metricx_model": args.metricx_model,
        "metricx_tokenizer": args.metricx_tokenizer,
        "cometkiwi_model": args.cometkiwi_model,
        "cometkiwi_python": str(args.cometkiwi_python),
        "device": "cuda:0",
    }
    return config, detector_labels


def language_check(rows, glotlid, detector_labels):
    import fasttext

    model = fasttext.load_model(str(glotlid))
    available = {label.removeprefix("__label__") for label in model.get_labels()}
    texts = [r["hypothesis"].replace("\n", " ").strip() for r in rows]
    # The batch API avoids fastText 0.9.3's NumPy 2 problem with single strings (as rl-infra does).
    labels = [ls[0].removeprefix("__label__") for ls in model.predict(texts)[0]]
    expected = {lang: detector_labels(lang, available) for lang in {r["tgt_lang"] for r in rows}}
    return [bool(t) and label in expected[r["tgt_lang"]] for r, t, label in zip(rows, texts, labels, strict=True)]


def summary(rows, key):
    from sacrebleu.metrics import CHRF as Chrf

    chrf = Chrf(**CHRF)
    groups = {}
    for r in rows:
        # English has no resource band: its tgt_ft_resourcedness is None.
        name = f"{r['src_lang']}->{r['tgt_lang']}" if key == "direction" else r[key] or "english"
        groups.setdefault(name, []).append(r)
    result = []
    for name, members in sorted(groups.items()):
        line = {"group_by": key, "group": name, "rows": len(members)}
        line["chrf_pp"] = chrf.corpus_score([m["hypothesis"] for m in members], [[m["target"] for m in members]]).score
        line["language_match"] = sum(m["language_match"] for m in members) / len(members)
        for metric in ("metricx_error", "cometkiwi"):
            values = [m[metric] for m in members if m.get(metric) is not None]
            line[metric] = sum(values) / len(values) if values else None
        line["truncated"] = sum(m["truncated"] for m in members) / len(members)
        result.append(line)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("translations", type=Path, help="Output of mt_eval/generate.py")
    parser.add_argument("--rl-infra", type=Path, required=True)
    parser.add_argument("--walar", type=Path, required=True)
    parser.add_argument("--glotlid", type=Path, required=True, help="GlotLID model.bin")
    parser.add_argument("--metricx-model", default="google/metricx-24-hybrid-xxl-v2p6-bfloat16")
    parser.add_argument("--metricx-tokenizer", default="google/mt5-xl")
    parser.add_argument("--cometkiwi-model", default="Unbabel/wmt22-cometkiwi-da")
    parser.add_argument("--cometkiwi-python", type=Path, help="Python of the COMET environment; omit to skip Kiwi")
    parser.add_argument("--skip-metricx", action="store_true")
    args = parser.parse_args()
    import subprocess

    commit = subprocess.check_output(["git", "-C", str(args.rl_infra), "rev-parse", "HEAD"], text=True).strip()
    if commit != RL_INFRA_COMMIT:
        raise ValueError(f"rl-infra checkout is at {commit}, expected {RL_INFRA_COMMIT}")
    config, detector_labels = scorers(args)
    rows = pq.read_table(args.translations).to_pylist()
    for r, match in zip(rows, language_check(rows, args.glotlid, detector_labels), strict=True):
        r["language_match"] = match
    if not args.skip_metricx:
        from mt_reward.metricx import MetricXReward

        metricx = MetricXReward(config)
        for r in rows:  # MetricXReward returns the negated error
            r["metricx_error"] = -metricx.score(r["source"], r["hypothesis"], r["target"]) if r["hypothesis"] else 25.0
        del metricx
    if args.cometkiwi_python:
        from mt_reward.cometkiwi import CometKiwiReward

        kiwi = CometKiwiReward(config)
        for r in rows:
            r["cometkiwi"] = kiwi.score(r["source"], r["hypothesis"]) if r["hypothesis"] else 0.0
        kiwi.close()
    stem = args.translations.with_suffix("")
    pq.write_table(pa.Table.from_pylist(rows), f"{stem}.scores.parquet")
    lines = [line for key in GROUPS for line in summary(rows, key)]
    with open(f"{stem}.summary.jsonl", "w") as stream:
        stream.writelines(json.dumps(line) + "\n" for line in lines)
    for line in lines:
        if line["group_by"] != "direction":
            print(json.dumps(line))


if __name__ == "__main__":
    main()
