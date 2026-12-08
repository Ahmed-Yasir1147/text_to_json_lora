import gc

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from .config import (
    BASE_MODEL_PATH,
    FINE_TUNED_MODEL_PATH,
    LEARNING_RATE,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_RANK,
    MAX_LENGTH,
    NUM_TRAIN_EPOCHS,
    TARGET_MODULES,
    WEIGHT_DECAY,
)
from .data_utils import build_json_prompt, clean_split, load_dataset, split_dataset


def _tokenize_example(example, tokenizer):
    messages = [
        {"role": "user", "content": build_json_prompt(example["text_clean"])},
        {"role": "assistant", "content": example["json_clean"]},
    ]
    conversation = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    encoded = tokenizer(
        conversation,
        truncation=True,
        max_length=MAX_LENGTH,
        add_special_tokens=False,
    )
    encoded["labels"] = encoded["input_ids"].copy()
    return encoded


def _tokenize_split(split, tokenizer):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return split.map(
        _tokenize_example,
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=split.column_names,
    )


def _make_collator(tokenizer):
    def collate(features):
        model_inputs = [
            {"input_ids": feature["input_ids"], "attention_mask": feature["attention_mask"]}
            for feature in features
        ]
        batch = tokenizer.pad(model_inputs, padding=True, return_tensors="pt")
        padded_length = batch["input_ids"].shape[1]
        batch["labels"] = torch.tensor([
            feature["labels"] + [-100] * (padded_length - len(feature["labels"]))
            for feature in features
        ])
        return batch

    return collate


def train_best_model():
    """Fine-tune the selected LoRA configuration and save its adapter."""
    if not BASE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Base model not found: {BASE_MODEL_PATH}")

    dataset = load_dataset()
    train_data, validation_data, _ = split_dataset(dataset)
    train_data = clean_split(train_data)
    validation_data = clean_split(validation_data)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    tokenized_train = _tokenize_split(train_data, tokenizer)
    tokenized_validation = _tokenize_split(validation_data, tokenizer)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    training_dtype = torch.bfloat16 if use_bf16 else torch.float16 if use_fp16 else torch.float32
    model_options = {"torch_dtype": training_dtype}
    if torch.cuda.is_available():
        model_options["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH, **model_options)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=LORA_RANK,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            target_modules=TARGET_MODULES,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        ),
    )

    training_args = TrainingArguments(
        output_dir=str(FINE_TUNED_MODEL_PATH),
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        eval_strategy="no",
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=10,
        fp16=use_fp16,
        bf16=use_bf16,
        seed=42,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_validation,
        data_collator=_make_collator(tokenizer),
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(str(FINE_TUNED_MODEL_PATH))
    tokenizer.save_pretrained(FINE_TUNED_MODEL_PATH)
    print(f"Fine-tuned adapter saved to: {FINE_TUNED_MODEL_PATH}")

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return FINE_TUNED_MODEL_PATH


if __name__ == "__main__":
    train_best_model()
