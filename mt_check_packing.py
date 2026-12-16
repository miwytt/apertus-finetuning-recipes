"""Check that packed documents attend only to themselves with SDPA: the loss of each document must not change when it
is packed after others (TRL's BFD packing resets position_ids per document; transformers masks by them, but only
without a KV cache, as in training).

    python mt_check_packing.py <model> <validation.parquet> [attention, default sdpa]
"""

import sys

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer


def losses(model, ids, positions, lengths):
    with torch.no_grad():
        logits = model(input_ids=ids[None], position_ids=positions[None], use_cache=False).logits[0].float()
    nll = torch.nn.functional.cross_entropy(logits[:-1], ids[1:], reduction="none")
    out, start = [], 0
    for n in lengths:  # next-token loss within each document only
        out.append(nll[start : start + n - 1].mean().item())
        start += n
    return out


def main(model_path, validation, implementation="sdpa"):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    attention = {"": implementation, "text_config": implementation, "vision_tokenizer_config": "eager", "audio_tokenizer_config": "eager"}
    model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation=attention)
    model.to("cuda").eval()
    rows = pq.read_table(validation, columns=["prompt", "completion"]).slice(0, 4).to_pylist()
    docs = [
        torch.tensor(tokenizer.apply_chat_template(r["prompt"] + r["completion"], return_dict=True)["input_ids"],
                     device="cuda")
        for r in rows
    ]
    lengths = [len(d) for d in docs]
    alone = [losses(model, d, torch.arange(len(d), device="cuda"), [len(d)])[0] for d in docs]
    ids = torch.cat(docs)
    packed = losses(model, ids, torch.cat([torch.arange(n, device="cuda") for n in lengths]), lengths)
    leaky = losses(model, ids, torch.arange(len(ids), device="cuda"), lengths)  # one long document: cross-attention
    for n, a, p, l in zip(lengths, alone, packed, leaky, strict=True):
        print(f"{n:6d} tokens  alone {a:.4f}  packed {p:.4f}  unmasked {l:.4f}")
    worst = max(abs(a - p) for a, p in zip(alone, packed))
    print(f"{implementation}: max |alone - packed| = {worst:.4f}")
    assert worst < 0.02, "packed documents see each other"


if __name__ == "__main__":
    main(*sys.argv[1:])
