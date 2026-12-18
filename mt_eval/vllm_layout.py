"""Give a trained Apertus 1.5 directory the base model's file layout, which vLLM needs.

Training saves one model.safetensors, but vLLM's Apertus 1.5 loader reads only
model-apertus-model-*.safetensors plus the vision and audio tokenizer files, and
it needs processor_config.json. This splits the tensors by name prefix (copying
bytes, no torch) and copies the processor files from the base model.
Usage: python mt_eval/vllm_layout.py <model dir> <base model dir>
"""

import json
import shutil
import struct
import sys
from pathlib import Path

FILES = {  # output file: tensor name prefixes, as in the base model
    "model-apertus-model-00001-of-00001.safetensors": ("model.language_model.", "lm_head."),
    "model-vision_tokenizer-model.safetensors": ("model.vision_tokenizer.",),
    "model-wavtokenizer-model.safetensors": ("model.audio_tokenizer.",),
}
CHUNK = 1 << 26


def header(path):
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(size)), 8 + size


def split(source, directory):
    tensors, start = header(source)
    metadata = tensors.pop("__metadata__", None)
    groups = {name: {k: v for k, v in tensors.items() if k.startswith(prefixes)} for name, prefixes in FILES.items()}
    assert sum(map(len, groups.values())) == len(tensors), "tensors outside the known prefixes"
    with open(source, "rb") as src:
        for name, group in groups.items():
            offset, out = 0, ({"__metadata__": metadata} if metadata else {})
            for key, info in sorted(group.items(), key=lambda kv: kv[1]["data_offsets"][0]):
                begin, end = info["data_offsets"]
                out[key] = {**info, "data_offsets": [offset, offset + end - begin]}
                offset += end - begin
            raw = json.dumps(out, separators=(",", ":")).encode()
            raw += b" " * (-len(raw) % 8)
            tmp = directory / (name + ".tmp")
            with open(tmp, "wb") as dst:
                dst.write(struct.pack("<Q", len(raw)) + raw)
                for key in out:
                    if key == "__metadata__":
                        continue
                    begin, end = group[key]["data_offsets"]
                    src.seek(start + begin)
                    left = end - begin
                    while left:
                        data = src.read(min(CHUNK, left))
                        dst.write(data)
                        left -= len(data)
            assert header(tmp)[0].keys() == out.keys() and tmp.stat().st_size == 8 + len(raw) + offset
            tmp.rename(directory / name)


def main():
    directory, base = map(Path, sys.argv[1:3])
    if not all((directory / name).exists() for name in FILES):
        split(directory / "model.safetensors", directory)
    for name in ("processor_config.json", "special_tokens_map.json"):
        if not (directory / name).exists():
            shutil.copy(base / name, directory / name)


if __name__ == "__main__":
    main()
