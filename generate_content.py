from pathlib import Path
from functools import lru_cache

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from generate_data import build_prompt

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "fine_tuned"

BASE_MODEL = "google/flan-t5-small"


@lru_cache(maxsize=2)
def load_model(model_type):

    if model_type == "Fine-tuned":

        if not (
            MODEL_DIR / "model.safetensors"
        ).exists():

            raise FileNotFoundError(
                "Fine-tuned model not found. "
                "Run train_model.py first."
            )

        model_path = str(MODEL_DIR)

    else:

        model_path = BASE_MODEL

    tokenizer = AutoTokenizer.from_pretrained(
        model_path
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path
    )

    model.eval()

    return tokenizer, model


def generate_content(

    category,

    business_input,

    model_type="Fine-tuned",

    max_new_tokens=160,

    num_beams=2

):

    tokenizer, model = load_model(
        model_type
    )

    prompt = build_prompt(
        category, business_input
    )

    inputs = tokenizer(

        prompt,

        return_tensors="pt",

        truncation=True,

        max_length=256
    )

    with torch.inference_mode():

        output = model.generate(

            **inputs,

            max_new_tokens=max_new_tokens,

            num_beams=num_beams,

            do_sample=False,

            early_stopping=(
                num_beams > 1
            )
        )

    generated_text = tokenizer.decode(

        output[0],

        skip_special_tokens=True
    )

    return generated_text


if __name__ == "__main__":

    category = "Marketing Copy"

    business_input = (
        "Product: Premium Tea. "
        "Feature: Natural aroma. "
        "Discount: 15%. "
        "Audience: Families. "
        "Market: Delhi."
    )

    for model_type in [
        "Pretrained",
        "Fine-tuned"
    ]:

        print("\nMODEL:", model_type)

        result = generate_content(

            category,

            business_input,

            model_type
        )

        print(result)