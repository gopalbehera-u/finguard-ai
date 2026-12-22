from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from finguard.config import ROOT_DIR, get_settings


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def adapter_dir() -> Path | None:
    """Return the LoRA adapter folder if a trained adapter is present, else None.
    Set FINGUARD_NO_ADAPTER=1 to ignore the adapter (used to test the base model)."""
    import os

    if os.getenv("FINGUARD_NO_ADAPTER") == "1":
        return None
    path = ROOT_DIR / get_settings().model.adapter_path
    return path if (path / "adapter_config.json").exists() else None


@lru_cache
def load_model():
    """Load tokenizer + model once. Attaches the LoRA adapter when available."""
    cfg = get_settings().model
    device = pick_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(cfg.name)
    model = AutoModelForCausalLM.from_pretrained(cfg.name, dtype=dtype)

    adapter = adapter_dir()
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))

    model.to(device)
    model.eval()
    return tokenizer, model


def model_info() -> dict:
    """Which model is configured and whether an adapter is attached."""
    return {
        "base_model": get_settings().model.name,
        "adapter": str(adapter_dir()) if adapter_dir() else None,
        "device": pick_device(),
    }