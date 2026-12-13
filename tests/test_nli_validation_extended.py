
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

# Include the subject and its description, not just the sentence
# containing the pronoun "They".
EVIDENCE = (
    "Security Groups act as virtual firewalls for AWS resources. "
    "They can be configured to allow only required network connections."
)

TEST_CASES = [
    {
        "claim": (
            "Security Groups can be configured to allow only "
            "required network connections."
        ),
        "expected": "entailment",
        "description": "Direct capability statement"
    },
    {
        "claim": (
            "Security Groups may be configured to allow only "
            "necessary network connections."
        ),
        "expected": "entailment",
        "description": "Capability paraphrase"
    },
    {
        "claim": (
            "Security Groups always allow every network connection."
        ),
        "expected": "neutral",
        "description": "Unsupported universal claim"
    },
    {
        "claim": (
            "Security Groups cannot be configured to allow "
            "required network connections."
        ),
        "expected": "contradiction",
        "description": "Denial of documented capability"
    },
    {
        "claim": (
            "Security Groups are currently configured to allow "
            "required network connections."
        ),
        "expected": "neutral",
        "description": "Unverified current configuration"
    },
    {
        "claim": (
            "Security Groups automatically allow all network traffic."
        ),
        "expected": "neutral",
        "description": "Unsupported unrestricted traffic claim"
    },
    {
        "claim": (
            "AWS CloudTrail records account activity."
        ),
        "expected": "neutral",
        "description": "Unrelated service claim"
    },
    {
        "claim": (
            "Security Groups are incapable of allowing "
            "required network connections."
        ),
        "expected": "contradiction",
        "description": "Capability contradiction"
    }
]


def main():

    print("\nCONTEXT-AWARE NLI VALIDATION")
    print("=" * 85)

    print("\nLoading NLI model...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    model.eval()

    label_mapping = {
        int(index): label.lower().strip()
        for index, label in model.config.id2label.items()
    }

    print("\nModel labels:")
    print(label_mapping)

    print("\nREFERENCE EVIDENCE:")
    print(EVIDENCE)

    correct = 0
    incorrect = 0

    for index, test in enumerate(TEST_CASES, start=1):

        inputs = tokenizer(
            EVIDENCE,
            test["claim"],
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

        scores = {
            label_mapping[i]: probabilities[i].item()
            for i in range(len(probabilities))
        }

        predicted = max(scores, key=scores.get)
        expected = test["expected"]

        if predicted == expected:
            result = "CORRECT"
            correct += 1
        else:
            result = "INCORRECT"
            incorrect += 1

        print(f"\nTEST {index}: {test['description']}")
        print("-" * 85)

        print(f"Claim: {test['claim']}")
        print(f"Expected: {expected.upper()}")
        print(f"Predicted: {predicted.upper()}")

        print("\nClass probabilities:")

        for label, score in sorted(scores.items()):
            print(f"  {label}: {score:.4f}")

        print(f"\nResult: {result}")

    total = len(TEST_CASES)

    print("\n" + "=" * 85)
    print("EVALUATION SUMMARY")
    print("=" * 85)

    print(f"Total cases: {total}")
    print(f"Correct: {correct}")
    print(f"Incorrect: {incorrect}")
    print(f"Accuracy: {correct / total:.2%}")

    print("\nIMPORTANT:")
    print(
        "Expected labels are manually assigned. Neutral means "
        "the evidence does not establish the claim or its opposite. "
        "This small experiment does not establish production reliability."
    )

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()

