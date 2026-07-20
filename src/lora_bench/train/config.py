"""Training configuration (pure dataclass, no heavy deps).

Importable and testable without torch; the trainer consumes this object.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LoraTrainConfig:
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    train_file: str = "data/train.chat.jsonl"
    val_file: str = "data/val.chat.jsonl"
    output_dir: str = "outputs/lora-qwen"

    # LoRA hyperparameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = field(
        default_factory=lambda: ("q_proj", "k_proj", "v_proj", "o_proj")
    )

    # Optimization
    epochs: int = 3
    learning_rate: float = 2e-4
    batch_size: int = 8
    grad_accum: int = 2
    max_seq_len: int = 512
    warmup_ratio: float = 0.03

    # Runtime
    load_in_4bit: bool = True
    seed: int = 42

    def validate(self) -> None:
        """Fail fast on nonsensical configs."""
        if self.lora_r <= 0 or self.lora_alpha <= 0:
            raise ValueError("lora_r and lora_alpha must be positive")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError("lora_dropout must be in [0, 1)")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not self.target_modules:
            raise ValueError("target_modules must not be empty")
