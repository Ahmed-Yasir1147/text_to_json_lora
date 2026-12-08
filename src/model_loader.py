from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import (
    BASE_MODEL_NAME,
    BASE_MODEL_PATH,
    FINE_TUNED_MODEL_PATH,
)


def _resolve_adapter_path():
    """Use the configured adapter, with a fallback to the existing final_adapter folder."""
    if FINE_TUNED_MODEL_PATH.is_dir():
        return FINE_TUNED_MODEL_PATH

    fallback_path = FINE_TUNED_MODEL_PATH.parent / "final_adapter"
    if fallback_path.is_dir():
        return fallback_path

    raise FileNotFoundError(
        "LoRA adapter not found. Checked: "
        f"{FINE_TUNED_MODEL_PATH} and {fallback_path}"
    )


def _resolve_base_model_source():
    """Use a complete local base model, or its Hugging Face Hub ID."""
    has_config = (BASE_MODEL_PATH / "config.json").is_file()
    has_weights = any(BASE_MODEL_PATH.glob("*.safetensors")) or any(
        BASE_MODEL_PATH.glob("pytorch_model*.bin")
    )

    if has_config and has_weights:
        return str(BASE_MODEL_PATH)

    return BASE_MODEL_NAME


def _load_model(adapter_path=None):
    base_model_source = _resolve_base_model_source()
    tokenizer_source = base_model_source

    if adapter_path is not None:
        adapter_path = Path(adapter_path)
        if not adapter_path.is_dir():
            raise FileNotFoundError(f"LoRA adapter not found: {adapter_path}")

        # The saved adapter may contain the tokenizer even when the base model is not local.
        if (adapter_path / "tokenizer.json").is_file():
            tokenizer_source = str(adapter_path)

    print(f"Loading tokenizer from: {tokenizer_source}")
    print(f"Loading base model from: {base_model_source}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)

    load_options = {"torch_dtype": "auto"}
    if torch.cuda.is_available():
        load_options["device_map"] = "auto"
    else:
        load_options["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        base_model_source,
        **load_options,
    )

    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return tokenizer, model


def load_base_model():
    """Load the base model without an adapter."""
    return _load_model()


def load_finetuned_model():
    """Load the base model with the saved best-config LoRA adapter attached."""
    return _load_model(_resolve_adapter_path())
