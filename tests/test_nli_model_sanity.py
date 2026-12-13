
import csv
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

TEST_CASES = [
    {
        "name": "Direct entailment",
        "premise": "A dog is running through a field.",
        "hypothesis": "An animal is running outdoors.",
        "expected": "entailment",
    },
    {
        "name": "Paraphrased entailment",
        "premise": (
            "The company must configure and manage "
            "these services properly to maintain security."
        ),
        "hypothesis": (
            "The company is responsible for configuring "
            "and managing its services."
        ),
        "expected": "entailment",
    },
    {
        "name": "Neutral evidence",
        "premise": (
            "AWS CloudTrail records AWS account "
            "and API activities for monitoring."
        ),
        "hypothesis": (
            "Customers must protect application data."
        ),
        "expected": "neutral",
    },
    {
        "name": "Direct contradiction",
        "premise": (
            "Security groups allow only permitted "
            "network connections."
        ),
        "hypothesis": (
            "Security groups allow every network connection."
        ),
        "expected": "contradiction",
    },
]


def main():

    print("\nNLI MODEL SANITY CHECK")
    print("=" * 85)

    print("\nLoading model...")

    model = CrossEncoder(MODEL_NAME)

    print("Model loaded.")

    # Read the actual model label mapping.
    config = model.model.config

    id2label = config.id2label

    print("\nMODEL CONFIGURATION")
    print("=" * 85)

    print("Model:", MODEL_NAME)
    print("Number of labels:", config.num_labels)
    print("Label mapping:", id2label)

    # Normalize label names.
    label_mapping = {
        int(index): str(label).lower()
        for index, label in id2label.items()
    }

    required_labels = {
        "entailment",
        "contradiction",
        "neutral",
    }

    available_labels = set(label_mapping.values())

    if not required_labels.issubset(available_labels):
        raise ValueError(
            "Unexpected NLI label mapping. "
            f"Available labels: {label_mapping}"
        )

    print("\nRunning controlled examples...")

    results = []

    for case in TEST_CASES:

        premise = case["premise"]
        hypothesis = case["hypothesis"]

        # Correct NLI order:
        # Premise first, hypothesis second.
        encoded = model.tokenizer(
            premise,
            hypothesis,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        encoded = {
            key: value.to(model.device)
            for key, value in encoded.items()
        }

        with torch.no_grad():
            output = model.model(**encoded)

            probabilities = torch.softmax(
                output.logits,
                dim=-1
            )[0]

        scores = {
            label_mapping[index]: float(probabilities[index])
            for index in range(len(probabilities))
        }

        predicted_label = max(
            scores,
            key=scores.get
        )

        expected_label = case["expected"]

        passed = predicted_label == expected_label

        results.append({
            "test": case["name"],
            "premise": premise,
            "hypothesis": hypothesis,
            "expected": expected_label,
            "predicted": predicted_label,
            "entailment": scores["entailment"],
            "contradiction": scores["contradiction"],
            "neutral": scores["neutral"],
            "passed": passed,
        })

        print("\n" + "-" * 85)
        print("TEST:", case["name"])
        print("Expected:", expected_label)
        print("Predicted:", predicted_label)

        print(
            f"Entailment:    {scores['entailment']:.4f}"
        )
        print(
            f"Contradiction: {scores['contradiction']:.4f}"
        )
        print(
            f"Neutral:       {scores['neutral']:.4f}"
        )

        print("Result:", "PASS" if passed else "FAIL")

    # Save detailed results.
    report_directory = Path("reports")
    report_directory.mkdir(exist_ok=True)

    output_file = (
        report_directory / "nli_model_sanity.csv"
    )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    passed_count = sum(
        result["passed"] for result in results
    )

    print("\n" + "=" * 85)
    print("SANITY CHECK SUMMARY")
    print("=" * 85)

    print("Total tests:", len(results))
    print("Passed:", passed_count)
    print("Failed:", len(results) - passed_count)

    print(
        f"Accuracy: {passed_count / len(results) * 100:.2f}%"
    )

    print("\nCSV saved:", output_file)


if __name__ == "__main__":
    main()
