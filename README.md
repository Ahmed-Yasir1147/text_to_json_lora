# JSON Generation with LoRA

Fine-tuning **Qwen2.5-1.5B-Instruct** with LoRA to convert issue reports into JSON that follows a schema. This repository contains the research notebook, reusable training and inference code, and the final evaluation comparing the base and fine-tuned models.

## Project Overview

Each dataset example contains an issue description, a JSON schema, and a target JSON object. The model receives the description and schema and generates the target JSON.

Dataset: [`suneeldk/text-json`](https://huggingface.co/datasets/suneeldk/text-json) — approximately 2,000 examples.

The notebook splits the dataset into 80% training, 10% validation, and 10% test data (about 1,600 / 200 / 200 examples). It separates the target at `### Output:` while retaining the schema in the input. Cleaning includes HTML artifact removal and whitespace normalization.

## Approach

### Manual LoRA experiments

Rank and alpha were tested manually using validation data. The selected values were **rank 16** and **alpha 32**. Each manual experiment was compared with the same quick validation metrics: JSON validity, exact match, and field-level precision, recall, and F1.

### Optuna search

With rank and alpha fixed at their selected values, Optuna searched learning rate, LoRA dropout, and weight decay. The notebook ran four trials, one epoch per trial, and evaluated each trial on a 30-example validation sample to keep the search practical.

The final configuration was then trained for three epochs:

| Parameter | Value |
|---|---:|
| Base model | Qwen/Qwen2.5-1.5B-Instruct |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| Learning rate | 0.0002 |
| LoRA dropout | 0.10 |
| Weight decay | 0.01 |
| Epochs | 3 |
| Maximum sequence length | 512 tokens |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |

## Final Evaluation: Base vs. Fine-tuned

Both models were evaluated on the held-out 200-example test set.

| Metric | Base model | Fine-tuned model |
|---|---:|---:|
| Evaluated examples | 200 | 200 |
| JSON validity | 25.50% | 100.00% |
| Schema compliance | 58.82% (51 valid JSONs checked) | 30.00% (200 checked) |
| Exact match | 1.50% | 31.00% |
| Field precision | 67.61% | 81.72% |
| Field recall | 17.92% | 81.78% |
| Field F1 | 28.33% | 81.75% |
| Human-reviewed hallucination rate | 18.75% | 9.19% |
| Custom benchmark score | 0.4453 | 0.7559 |

The custom benchmark assigns weights to JSON validity (10%), schema compliance (10%), exact match (10%), field precision (10%), field recall (10%), field F1 (25%), and hallucination safety (25%). It is a project-specific comparison score, not a standardized benchmark.

## Repository Structure

```text
.
├── notebooks/
│   └── lora_training_and_evaluation.ipynb
├── src/
│   ├── config.py
│   ├── data_utils.py
│   ├── inference.py
│   ├── model_loader.py
│   └── trainer.py
├── models/
│   └── README.md
├── requirements.txt
└── LICENSE
```

Model artifact locations and expected contents are described in [`models/README.md`](models/README.md). Base-model weights are ignored by Git because of their size.

## Setup and Inference

1. Create and activate a Python environment.
2. Install a PyTorch build that matches your hardware, then install the project dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Place the fine-tuned adapter in `models/fine_tuned/best_config_model/` (the loader also recognizes `models/fine_tuned/final_adapter/`). The base model can be stored in `models/base_model/`; if a complete local copy is absent, inference loads it from Hugging Face Hub.
4. Run the example:

   ```bash
   python -m src.inference
   ```

The example in `src/inference.py` shows how to pass an issue description and schema to `generate_json`. To train from source, place the complete base model in `models/base_model/` and run:

```bash
python -m src.trainer
```

## Limitations

- The dataset contains about 2,000 examples, and the Optuna search was intentionally limited to four trials and one epoch per trial.
- The fine-tuned model achieved 100% JSON validity, but schema compliance was 30%. Valid syntax does not guarantee that every output follows the requested schema.
- The benchmark weights are custom choices for this project.
- This repository presents the work as a research project and does not include a hosted demo.

## License

This project is licensed under the [MIT License](LICENSE). Model weights and the dataset may have separate licenses and terms; check those before redistribution.
