from pathlib import Path
from time import perf_counter
from collections import Counter

import re
import pandas as pd

from rouge_score import rouge_scorer

from generate_content import (
    generate_content,
    load_model
)

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(exist_ok=True)

scorer = rouge_scorer.RougeScorer(

    ["rouge1", "rouge2", "rougeL"],

    use_stemmer=True
)


def extract_numbers(text):

    text = str(text)

    text = text.replace(",", "")

    return Counter(
        re.findall(r"\d+(?:\.\d+)?", text)
    )


def numeric_consistency(reference, prediction):

    reference_numbers = extract_numbers(
        reference
    )

    predicted_numbers = extract_numbers(
        prediction
    )

    return float(
        reference_numbers == predicted_numbers
    )


def main():

    test_df = pd.read_csv(
        DATA_DIR / "test.csv"
    )

    # Use up to 3 unseen records per category
    # to keep CPU evaluation manageable.

    test_df = pd.concat([

        group.head(3)

        for _, group in test_df.groupby(
            "category"
        )

    ], ignore_index=True)

    evaluation_results = []

    for model_type in [
        "Pretrained",
        "Fine-tuned"
    ]:

        print("\nEvaluating:", model_type)

        # Load before timing inference
        load_model(model_type)

        for index, row in test_df.iterrows():

            start = perf_counter()

            prediction = generate_content(

                category=row["category"],

                business_input=row[
                    "business_input"
                ],

                model_type=model_type
            )

            elapsed = perf_counter() - start

            scores = scorer.score(

                row["response"],

                prediction
            )

            evaluation_results.append({

                "model": model_type,

                "category": row["category"],

                "business_input": row[
                    "business_input"
                ],

                "reference": row["response"],

                "prediction": prediction,

                "rouge1": scores[
                    "rouge1"
                ].fmeasure,

                "rouge2": scores[
                    "rouge2"
                ].fmeasure,

                "rougeL": scores[
                    "rougeL"
                ].fmeasure,

                "numeric_consistency":
                    numeric_consistency(

                        row["response"],

                        prediction
                    ),

                "generation_time_seconds":
                    elapsed
            })

            print(
                f"Completed {index + 1}"
                f"/{len(test_df)}"
            )

    results = pd.DataFrame(
        evaluation_results
    )

    metrics = [

        "rouge1",

        "rouge2",

        "rougeL",

        "numeric_consistency",

        "generation_time_seconds"
    ]

    summary = results.groupby(
        "model"
    )[metrics].mean()

    category_summary = results.groupby(

        ["model", "category"]

    )[metrics].mean()

    results.to_csv(

        RESULT_DIR / "evaluation_details.csv",

        index=False
    )

    summary.to_csv(

        RESULT_DIR / "model_comparison.csv"
    )

    category_summary.to_csv(

        RESULT_DIR / "category_comparison.csv"
    )

    print("\nMODEL COMPARISON")

    print(summary.round(4).to_string())

    print("\nCATEGORY COMPARISON")

    print(
        category_summary.round(4).to_string()
    )

    print("\nEvaluation completed.")

    print("Results saved in:", RESULT_DIR)


if __name__ == "__main__":
    main()