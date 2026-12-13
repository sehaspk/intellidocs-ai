
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

EVIDENCE = (
    "They can be configured to allow only required network connections."
)


TEST_CASES = [
    {
        "claim": (
            "Security Groups allow required network connections."
        ),
        "expected": "entailment",
        "description": "Compatible positive statement"
    },
    {
        "claim": (
            "Security Groups do not allow required network connections."
        ),
        "expected": "contradiction",
        "description": "Direct negation contradiction"
    },
    {
        "claim": (
            "Security Groups cannot allow required network connections."
        ),
        "expected": "contradiction",
        "description": "Cannot-based contradiction"
    },
    {
        "claim": (
            "Security Groups never allow required network connections."
        ),
        "expected": "contradiction",
        "description": "Never-based contradiction"
    },
    {
        "claim": (
            "Security Groups do not block required network connections."
        ),
        "expected": "neutral",
        "description": "Different wording with no direct contradiction"
    },
    {
        "claim": (
            "Security Groups are incapable of allowing "
            "required network connections."
        ),
        "expected": "contradiction",
        "description": "Contradiction without an explicit negation word"
    }
]


def load_model():

    print("\nLoading NLI model...")
    print(f"Model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    model.eval()

    return tokenizer, model


def get_label_mapping(model):

    mapping = {}

    for index, label in model.config.id2label.items():

        normalized = label.lower().strip()

        if normalized.startswith("label_"):
            raise ValueError(
                "The model does not provide readable class labels. "
                f"Raw mapping: {model.config.id2label}. "
                "Verify the checkpoint's label order before testing."
            )

        mapping[int(index)] = normalized

    required_labels = {
        "entailment",
        "contradiction",
        "neutral"
    }

    if not required_labels.issubset(set(mapping.values())):

        raise ValueError(
            f"Unexpected NLI labels: {mapping}"
        )

    return mapping


def predict_relationship(
    premise,
    hypothesis,
    tokenizer,
    model,
    label_mapping
):

    inputs = tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    scores = {}

    for index, probability in enumerate(probabilities):

        label = label_mapping[index]

        scores[label] = probability.item()

    predicted_label = max(
        scores,
        key=scores.get
    )

    confidence = scores[predicted_label]

    return predicted_label, confidence, scores


def main():

    print("\nNATURAL LANGUAGE INFERENCE VALIDATION")
    print("=" * 85)

    # Load model
    tokenizer, model = load_model()

    label_mapping = get_label_mapping(model)

    print("\nModel label mapping:")
    print(label_mapping)

    print("\nREFERENCE EVIDENCE:")
    print(EVIDENCE)

    print("\n" + "=" * 85)
    print("TEST RESULTS")
    print("=" * 85)

    correct = 0
    incorrect = 0

    for index, test in enumerate(TEST_CASES, start=1):

        claim = test["claim"]
        expected = test["expected"]

        predicted, confidence, scores = predict_relationship(
            EVIDENCE,
            claim,
            tokenizer,
            model,
            label_mapping
        )

        if predicted == expected:

            result = "CORRECT"
            correct += 1

        else:

            result = "INCORRECT"
            incorrect += 1

        print(f"\nTEST {index}: {test['description']}")
        print("-" * 85)

        print(f"Claim: {claim}")
        print(f"Expected: {expected.upper()}")
        print(f"Predicted: {predicted.upper()}")
        print(f"Confidence: {confidence:.4f}")

        print("\nClass probabilities:")

        for label, probability in sorted(scores.items()):

            print(f"  {label}: {probability:.4f}")

        print(f"\nResult: {result}")

    total = len(TEST_CASES)

    accuracy = correct / total if total else 0

    print("\n" + "=" * 85)
    print("EVALUATION SUMMARY")
    print("=" * 85)

    print(f"Total test cases: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {incorrect}")
    print(f"Accuracy: {accuracy:.2%}")

    print("\nIMPORTANT:")
    print(
        "NLI predictions are model estimates, not proof of factual "
        "correctness. This is a six-case controlled experiment, "
        "not a general reliability benchmark."
    )

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
