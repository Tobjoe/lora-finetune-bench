"""LoRA SFT training for German ticket intent classification.

This module is import-safe WITHOUT torch/transformers/peft/trl: all heavy imports
live inside functions. Running ``train()`` requires a CUDA GPU and the deps from
requirements-train.txt.

Run (on a GPU box / Colab):
    pip install -r requirements-train.txt
    python -m lora_bench.train.sft_lora --epochs 3 --lora-r 16

Smoke config (fast sanity check on a small GPU):
    python -m lora_bench.train.sft_lora --epochs 1 --batch-size 2 \
        --output-dir outputs/smoke
"""

from __future__ import annotations

import argparse

from lora_bench.train.config import LoraTrainConfig


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI mirroring LoraTrainConfig. Pure — no heavy deps."""
    d = LoraTrainConfig()
    p = argparse.ArgumentParser(description="LoRA SFT for ticket intent classification")
    p.add_argument("--base-model", default=d.base_model)
    p.add_argument("--train-file", default=d.train_file)
    p.add_argument("--val-file", default=d.val_file)
    p.add_argument("--output-dir", default=d.output_dir)
    p.add_argument("--lora-r", type=int, default=d.lora_r)
    p.add_argument("--lora-alpha", type=int, default=d.lora_alpha)
    p.add_argument("--lora-dropout", type=float, default=d.lora_dropout)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--learning-rate", type=float, default=d.learning_rate)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--grad-accum", type=int, default=d.grad_accum)
    p.add_argument("--max-seq-len", type=int, default=d.max_seq_len)
    p.add_argument("--no-4bit", dest="load_in_4bit", action="store_false")
    p.add_argument("--seed", type=int, default=d.seed)
    return p


def config_from_args(argv: list[str] | None = None) -> LoraTrainConfig:
    """Parse argv into a validated config. Testable without torch."""
    ns = build_arg_parser().parse_args(argv)
    cfg = LoraTrainConfig(
        base_model=ns.base_model,
        train_file=ns.train_file,
        val_file=ns.val_file,
        output_dir=ns.output_dir,
        lora_r=ns.lora_r,
        lora_alpha=ns.lora_alpha,
        lora_dropout=ns.lora_dropout,
        epochs=ns.epochs,
        learning_rate=ns.learning_rate,
        batch_size=ns.batch_size,
        grad_accum=ns.grad_accum,
        max_seq_len=ns.max_seq_len,
        load_in_4bit=ns.load_in_4bit,
        seed=ns.seed,
    )
    cfg.validate()
    return cfg


def _load_model_and_tokenizer(cfg: LoraTrainConfig):
    """Load base model (optionally 4-bit) + tokenizer. GPU only."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quant_config = None
    if cfg.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    return model, tokenizer


def _build_peft_config(cfg: LoraTrainConfig):
    from peft import LoraConfig

    return LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )


def train(cfg: LoraTrainConfig) -> str:
    """Run LoRA SFT and save the adapter. Returns the output directory. GPU only."""
    cfg.validate()
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = _load_model_and_tokenizer(cfg)
    peft_config = _build_peft_config(cfg)

    dataset = load_dataset(
        "json",
        data_files={"train": cfg.train_file, "validation": cfg.val_file},
    )

    sft_config = SFTConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        max_seq_length=cfg.max_seq_len,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        bf16=True,
        seed=cfg.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=peft_config,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    return cfg.output_dir


def main(argv: list[str] | None = None) -> None:
    cfg = config_from_args(argv)
    out = train(cfg)
    print(f"Saved LoRA adapter to {out}")


if __name__ == "__main__":
    main()
