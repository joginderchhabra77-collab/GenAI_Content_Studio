from pathlib import Path
import json
import torch

from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed
)

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models" / "fine_tuned"
RESULT_DIR = BASE_DIR / "results"

MODEL_NAME = "google/flan-t5-small"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


def main():

    set_seed(42)

    torch.set_num_threads(
        min(4, torch.get_num_threads())
    )

    print("Loading training data...")

    dataset = load_dataset(
        "csv",
        data_files={
            "train": str(DATA_DIR / "train.csv"),
            "validation": str(
                DATA_DIR / "validation.csv"
            )
        }
    )

    print("Loading pretrained model...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME
    )

    def preprocess(examples):

        inputs = tokenizer(
            examples["instruction"],
            max_length=256,
            truncation=True
        )

        targets = tokenizer(
            text_target=examples["response"],
            max_length=160,
            truncation=True
        )

        inputs["labels"] = targets["input_ids"]

        return inputs

    print("Tokenizing datasets...")

    tokenized_dataset = dataset.map(
        preprocess,
        batched=True,
        remove_columns=dataset[
            "train"
        ].column_names
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model
    )

    training_args = Seq2SeqTrainingArguments(

        output_dir=str(
            RESULT_DIR / "checkpoints"
        ),

        num_train_epochs=3,

        learning_rate=2e-4,

        per_device_train_batch_size=2,

        per_device_eval_batch_size=2,

        gradient_accumulation_steps=4,

        eval_strategy="epoch",

        save_strategy="no",

        logging_steps=10,

        optim="adafactor",

        weight_decay=0.01,

        use_cpu=True,

        fp16=False,

        dataloader_num_workers=0,

        dataloader_pin_memory=False,

        report_to="none",

        seed=42
    )

    trainer = Seq2SeqTrainer(

        model=model,

        args=training_args,

        train_dataset=tokenized_dataset[
            "train"
        ],

        eval_dataset=tokenized_dataset[
            "validation"
        ],

        processing_class=tokenizer,

        data_collator=data_collator
    )

    print("Starting fine-tuning...")

    train_result = trainer.train()

    print("Evaluating validation dataset...")

    validation_metrics = trainer.evaluate()

    print("Saving fine-tuned model...")

    trainer.save_model(str(MODEL_DIR))

    tokenizer.save_pretrained(
        str(MODEL_DIR)
    )

    metrics = {
        "training": train_result.metrics,
        "validation": validation_metrics
    }

    with open(
        RESULT_DIR / "training_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nFine-tuning completed.")
    print("Model saved in:", MODEL_DIR)
    print("Validation metrics:")
    print(validation_metrics)


if __name__ == "__main__":
    main()