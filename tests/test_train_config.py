"""Tests that the training module is import-safe without torch and parses config."""

import sys

import pytest

from lora_bench.train.config import LoraTrainConfig
from lora_bench.train.sft_lora import config_from_args


def test_train_module_imports_without_torch():
    # torch must not be pulled in merely by importing the training module.
    assert "torch" not in sys.modules


def test_default_config_is_valid():
    LoraTrainConfig().validate()


def test_config_from_args_overrides():
    cfg = config_from_args(["--lora-r", "8", "--epochs", "1", "--no-4bit"])
    assert cfg.lora_r == 8
    assert cfg.epochs == 1
    assert cfg.load_in_4bit is False


def test_invalid_lora_r_rejected():
    with pytest.raises(ValueError):
        LoraTrainConfig(lora_r=0).validate()


def test_invalid_dropout_rejected():
    with pytest.raises(ValueError):
        LoraTrainConfig(lora_dropout=1.5).validate()


def test_invalid_epochs_via_cli():
    with pytest.raises(ValueError):
        config_from_args(["--epochs", "0"])
