# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
accelerate launch \
    --config_file configs/zero3.yaml \
    sft_train.py \
    --config configs/sft_lora.yaml \
    --model_name_or_path swiss-ai/Apertus-8B-Instruct-2509 \

Translation SFT (configs/sft_mt.yaml): --train_files and --validation_file read local Parquet files of
conversational prompt/completion rows; the loss covers the completion only. Validation rows are split by
--validation_group_column, so that the trainer reports one loss per group (eval_<group>_loss).
"""

import glob
from dataclasses import dataclass, field

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, TrainerCallback
from trl import (
    ModelConfig,
    ScriptArguments,
    SFTConfig,
    SFTTrainer,
    TrlParser,
    get_peft_config,
)


@dataclass
class MTScriptArguments(ScriptArguments):
    dataset_name: str | None = field(default=None, metadata={"help": "Hub dataset; or use --train_files."})
    train_files: str | None = field(default=None, metadata={"help": "Glob of local training Parquet files."})
    validation_file: str | None = field(default=None, metadata={"help": "Local validation Parquet file."})
    validation_group_column: str | None = field(default=None, metadata={"help": "One eval loss per value."})
    max_train_rows: int | None = field(default=None, metadata={"help": "Use N random rows (tests)."})
    drop_longer_than: int | None = field(
        default=None, metadata={"help": "Drop training rows whose `tokens` column exceeds this, instead of truncating."}
    )
    log_memory: bool = field(default=False, metadata={"help": "Print the peak GPU memory of every rank."})


class PeakMemory(TrainerCallback):
    """Peak allocated and reserved GPU memory since the previous step, per rank."""

    def on_step_end(self, args, state, control, **kwargs):
        gib = 2**30
        print(
            f"[rank {args.process_index}] step {state.global_step}: "
            f"peak allocated {torch.cuda.max_memory_allocated() / gib:.1f} GiB, "
            f"peak reserved {torch.cuda.max_memory_reserved() / gib:.1f} GiB",
            flush=True,
        )
        torch.cuda.reset_peak_memory_stats()


def load_model(model_args, training_args):
    use_cache = not training_args.gradient_checkpointing
    kwargs = dict(dtype=model_args.dtype, attn_implementation=model_args.attn_implementation)
    if AutoConfig.from_pretrained(model_args.model_name_or_path).model_type != "apertus1p5":
        return AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path, use_cache=use_cache, **kwargs)
    # Apertus 1.5 is one multimodal checkpoint. Text training keeps the whole model, so that the saved checkpoint
    # serves as before, and freezes the image and audio tokenizers, which text rows never reach.
    # Its vision tokenizer supports only eager attention; the requested one goes to the language model.
    attention = model_args.attn_implementation
    kwargs["attn_implementation"] = {
        "": attention,
        "text_config": attention,
        "vision_tokenizer_config": "eager",
        "audio_tokenizer_config": "eager",
    }
    # Load it whole, outside zero.Init: the audio tokenizer's weight norm cannot be built from partitioned
    # parameters. Every rank holds the full model on CPU until DeepSpeed partitions it in the trainer.
    from transformers.integrations import deepspeed as hf_deepspeed

    reference = hf_deepspeed._hf_deepspeed_config_weak_ref
    hf_deepspeed.unset_hf_deepspeed_config()
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_args.model_name_or_path, **kwargs)
    finally:
        hf_deepspeed._hf_deepspeed_config_weak_ref = reference
    # The multimodal class takes no use_cache argument: set it on the configs instead.
    for config in (model.config, getattr(model.config, "text_config", None)):
        if config is not None:
            config.use_cache = use_cache
    for name, parameter in model.named_parameters():
        if ".vision_tokenizer." in name or ".audio_tokenizer." in name:
            parameter.requires_grad_(False)
    return model


def load_data(script_args, training_args):
    if not script_args.train_files:
        dataset = load_dataset(script_args.dataset_name, name=script_args.dataset_config)
        evaluate = training_args.eval_strategy != "no"
        return dataset[script_args.dataset_train_split], dataset[script_args.dataset_test_split] if evaluate else None
    files = sorted(glob.glob(script_args.train_files))
    if not files:
        raise FileNotFoundError(script_args.train_files)
    keep = ["prompt", "completion"]
    train = load_dataset("parquet", data_files=files, split="train")
    if script_args.drop_longer_than:
        train = train.filter(lambda n: n <= script_args.drop_longer_than, input_columns="tokens")
    if script_args.max_train_rows:
        # A random subset: the first rows are all from the first file (Europarl sorts first).
        train = train.shuffle(seed=training_args.seed).select(range(min(script_args.max_train_rows, len(train))))
    train = train.select_columns(keep)
    if not script_args.validation_file:
        return train, None
    validation = load_dataset("parquet", data_files=script_args.validation_file, split="train")
    column = script_args.validation_group_column
    if not column:
        return train, validation.select_columns(keep)
    return train, {
        group: validation.filter(lambda v, g=group: v == g, input_columns=column).select_columns(keep)
        for group in sorted(set(validation[column]))
    }


def main(script_args, training_args, model_args):
    model = load_model(model_args, training_args)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset, eval_dataset = load_data(script_args, training_args)

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
        callbacks=[PeakMemory()] if script_args.log_memory else None,
    )

    trainer.train()
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((MTScriptArguments, SFTConfig, ModelConfig))
    script_args, training_args, model_args, _ = parser.parse_args_and_config(return_remaining_strings=True)
    main(script_args, training_args, model_args)
