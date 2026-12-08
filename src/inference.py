import json

import torch

from .data_utils import build_json_prompt, build_model_input


def generate_json(report_text, schema, tokenizer, model, max_new_tokens=256):
    """Generate and parse JSON for a report and its schema."""
    model_input = build_model_input(report_text, schema)
    messages = [{"role": "user", "content": build_json_prompt(model_input)}]
    input_tokens = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    input_tokens = input_tokens.to(model.get_input_embeddings().weight.device)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    with torch.inference_mode():
        output_tokens = model.generate(
            input_tokens,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_text = tokenizer.decode(
        output_tokens[0][input_tokens.shape[-1]:],
        skip_special_tokens=True,
    ).strip()
    try:
        return json.loads(generated_text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Model returned invalid JSON: {generated_text}") from error


def main():
    """Run one example using the saved fine-tuned model."""
    from .model_loader import load_finetuned_model

    tokenizer, model = load_finetuned_model()
    report = "My app crashes every time I try to open it after updating."
    schema = {
        "title": "string",
        "reporter": "string|null",
        "severity": "critical|high|medium|low",
        "steps_to_reproduce": ["string"],
        "expected": "string",
        "actual": "string",
        "environment": "string|null",
        "date": "ISO date|null",
    }
    result = generate_json(report, schema, tokenizer, model)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
