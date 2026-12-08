# Model Artifacts

This folder contains local model files. Large model weights are not required to be committed to Git. Git does not retain empty folders, and `models/base_model/` is excluded by the root `.gitignore`.

## Expected layout

```text
models/
├── base_model/
│   ├── config.json
│   ├── model*.safetensors
│   └── tokenizer files
└── fine_tuned/
    ├── best_config_model/
    │   ├── adapter_config.json
    │   ├── adapter_model.safetensors
    │   └── tokenizer files
    ├── final_adapter/       # recognized as a fallback adapter location
    └── optuna_trials_v3/    # optional notebook trial outputs and study database
```

## Base model

The expected base model is [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Save a complete local copy under `models/base_model/` when training locally. For inference, `src/model_loader.py` falls back to loading the base model from Hugging Face Hub if the local folder does not contain its configuration and weights.

## Fine-tuned adapter

Place the selected LoRA adapter under `models/fine_tuned/best_config_model/`. The loader also checks `models/fine_tuned/final_adapter/` if the configured directory is absent. The adapter must be available locally before running inference. If it is hosted separately, download it into one of these folders first.

Optuna trial adapters and the SQLite study database are optional artifacts; they are not needed for normal inference.
