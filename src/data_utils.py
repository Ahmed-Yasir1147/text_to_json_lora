import html
import json
import re

from datasets import load_dataset as hf_load_dataset

from .config import DATASET_NAME, JSON_TASK_INSTRUCTION


def split_input_target(example):
    """Keep input and schema in `text`; put output JSON in `json`."""
    input_text, output_marker, target_json = example["text"].partition("### Output:")
    if not output_marker:
        raise ValueError("Example is missing the ### Output: section")
    return {"text": input_text.strip(), "json": target_json.strip()}


def load_dataset(dataset_name=DATASET_NAME):
    """Load the Hugging Face dataset and separate input text from target JSON."""
    dataset = hf_load_dataset(dataset_name)
    return dataset.map(split_input_target)


def split_dataset(dataset, seed=42):
    """Split the dataset's train portion into 80% train, 10% validation, 10% test."""
    train_test = dataset["train"].train_test_split(test_size=0.2, seed=seed)
    validation_test = train_test["test"].train_test_split(test_size=0.5, seed=seed)
    return train_test["train"], validation_test["train"], validation_test["test"]


def clean_text(value):
    """Remove HTML tags and normalize whitespace."""
    if not isinstance(value, str):
        return value
    value = html.unescape(value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"[\t\r\n]+", " ", value)
    return re.sub(r"\s{2,}", " ", value).strip()


def clean_split(split):
    """Add cleaned copies of string columns to a dataset split."""
    string_columns = [
        column for column in split.column_names
        if any(isinstance(value, str) for value in split[column])
    ]
    return split.map(
        lambda batch: {
            f"{column}_clean": [clean_text(value) for value in batch[column]]
            for column in string_columns
        },
        batched=True,
    )


def build_model_input(report_text, schema):
    """Format a report and schema like the examples used during training."""
    schema_text = schema if isinstance(schema, str) else json.dumps(schema, ensure_ascii=False)
    return f"### Input: {report_text.strip()}\n### Schema: {schema_text}"


def build_json_prompt(model_input):
    """Add the JSON conversion instruction used during training."""
    return f"{JSON_TASK_INSTRUCTION}\n\n{model_input}"
