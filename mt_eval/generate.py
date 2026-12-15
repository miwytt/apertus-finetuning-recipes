"""Translate the BOUQuET dev panel (datatrove-translation-apertus) with vLLM, greedily, in the model's chat template.

Runs in the Apertus 1.5 container (its vLLM fork). Writes the panel's rows with a `hypothesis` column.
"""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from vllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Checkpoint folder or Hub id")
    parser.add_argument("--panel", type=Path, required=True, help="bouquet_dev.parquet")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="Only the quick_dev rows")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    panel = pq.read_table(args.panel)
    if args.quick:
        panel = panel.filter(pc.field("quick_dev"))
    llm = LLM(
        args.model,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=0.85,
        seed=0,
    )
    # The panel's `prompt` is a template with a {source} slot; replace, not format, since sources may hold braces.
    prompts = [p.replace("{source}", s) for p, s in zip(panel["prompt"].to_pylist(), panel["source"].to_pylist())]
    conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    outputs = llm.chat(conversations, sampling, chat_template_content_format="string", use_tqdm=True)
    hypotheses = [o.outputs[0].text.strip() for o in outputs]
    truncated = [o.outputs[0].finish_reason == "length" for o in outputs]
    table = panel.append_column("hypothesis", pa.array(hypotheses)).append_column("truncated", pa.array(truncated))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.replace_schema_metadata({"model": args.model}), args.output)
    print(f"{len(hypotheses)} translations, {sum(truncated)} stopped at max tokens -> {args.output}")


if __name__ == "__main__":
    main()
