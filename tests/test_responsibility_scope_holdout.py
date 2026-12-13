
from collections import defaultdict

from tests.test_responsibility_scope_classifier import classify_scope


HOLDOUT_CASES = [
    # Customer responsibilities
    ("Who controls access to resources inside an AWS account?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Which party is accountable for protecting application-level information?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who decides which users can access cloud resources?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who is expected to apply security patches to customer-managed systems?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who configures permissions for individual workloads?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Which side manages encryption settings for stored application data?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who reviews suspicious login activity in an organization's account?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who is in charge of securing software deployed by a tenant?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who determines the access rights of application users?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("What security work must the organization perform on its virtual machines?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who is accountable for configuring customer-managed firewalls?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Which party protects information processed by its own applications?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who should investigate unusual activity within a customer workload?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who manages identity policies created by an AWS customer?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who is expected to secure the operating system installed on a customer instance?",
     "CUSTOMER_RESPONSIBILITIES"),

    # AWS responsibilities
    ("Who safeguards the buildings containing AWS servers?",
     "AWS_RESPONSIBILITIES"),
    ("Who is accountable for maintaining the physical host machines?",
     "AWS_RESPONSIBILITIES"),
    ("Who manages the facilities used to deliver AWS cloud services?",
     "AWS_RESPONSIBILITIES"),
    ("Which party protects the physical computing infrastructure?",
     "AWS_RESPONSIBILITIES"),
    ("Who maintains the hardware beneath virtual machines?",
     "AWS_RESPONSIBILITIES"),
    ("Who is in charge of the cloud provider's physical network?",
     "AWS_RESPONSIBILITIES"),
    ("Who operates the infrastructure that runs AWS services?",
     "AWS_RESPONSIBILITIES"),
    ("Who secures the physical equipment in provider facilities?",
     "AWS_RESPONSIBILITIES"),
    ("Which party maintains the virtualization layer?",
     "AWS_RESPONSIBILITIES"),
    ("Who handles repairs to physical servers in AWS facilities?",
     "AWS_RESPONSIBILITIES"),
    ("Who protects the underlying infrastructure of the cloud platform?",
     "AWS_RESPONSIBILITIES"),
    ("Who maintains the data center power and cooling systems?",
     "AWS_RESPONSIBILITIES"),
    ("Which organization operates the physical facilities behind AWS?",
     "AWS_RESPONSIBILITIES"),
    ("Who manages the host infrastructure for cloud instances?",
     "AWS_RESPONSIBILITIES"),
    ("Who is responsible for securing the provider's hardware fleet?",
     "AWS_RESPONSIBILITIES"),

    # General questions
    ("Can you explain how cloud security works?",
     "GENERAL"),
    ("What is the purpose of an IAM policy?",
     "GENERAL"),
    ("How does encryption protect information?",
     "GENERAL"),
    ("What security tools does AWS offer?",
     "GENERAL"),
    ("Why is monitoring important in cloud environments?",
     "GENERAL"),
    ("Explain the concept of least privilege.",
     "GENERAL"),
    ("What is the difference between encryption at rest and in transit?",
     "GENERAL"),
    ("How do organizations benefit from cloud compliance standards?",
     "GENERAL"),
    ("What is the function of AWS CloudTrail?",
     "GENERAL"),
    ("Describe common cloud security threats.",
     "GENERAL"),
    ("How do Security Groups work?",
     "GENERAL"),
    ("What is the AWS Shared Responsibility Model?",
     "GENERAL"),
    ("Why are backups important for disaster recovery?",
     "GENERAL"),
    ("Explain the purpose of multi-factor authentication.",
     "GENERAL"),
    ("What is the difference between a customer and a cloud provider?",
     "GENERAL"),
]


LABELS = [
    "CUSTOMER_RESPONSIBILITIES",
    "AWS_RESPONSIBILITIES",
    "GENERAL",
]


def main():
    confusion = {
        actual: defaultdict(int)
        for actual in LABELS
    }

    correct = 0
    errors = []

    print("=" * 85)
    print("RESPONSIBILITY SCOPE CLASSIFIER - HELD-OUT EVALUATION")
    print("=" * 85)

    for query, expected in HOLDOUT_CASES:
        predicted = classify_scope(query)

        confusion[expected][predicted] += 1

        if predicted == expected:
            correct += 1
            status = "PASS"
        else:
            status = "FAIL"
            errors.append((query, expected, predicted))

        print(f"\n{status}")
        print(f"Query: {query}")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")

    total = len(HOLDOUT_CASES)

    print("\n" + "=" * 85)
    print("CONFUSION MATRIX")
    print("=" * 85)

    print(f"{'ACTUAL / PREDICTED':35} {'CUSTOMER':12} {'AWS':12} {'GENERAL':12}")

    for actual in LABELS:
        print(
            f"{actual:35} "
            f"{confusion[actual]['CUSTOMER_RESPONSIBILITIES']:<12} "
            f"{confusion[actual]['AWS_RESPONSIBILITIES']:<12} "
            f"{confusion[actual]['GENERAL']:<12}"
        )

    print("\n" + "=" * 85)
    print("FINAL METRICS")
    print("=" * 85)

    print(f"Total examples: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {total - correct}")
    print(f"Accuracy: {correct / total * 100:.2f}%")

    print("\nCLASS-WISE METRICS")

    for label in LABELS:
        tp = confusion[label][label]

        fp = sum(
            confusion[other][label]
            for other in LABELS if other != label
        )

        fn = sum(
            confusion[label][other]
            for other in LABELS if other != label
        )

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        print(f"\n{label}")
        print(f"Precision: {precision * 100:.2f}%")
        print(f"Recall: {recall * 100:.2f}%")
        print(f"F1: {f1 * 100:.2f}%")

    print("\n" + "=" * 85)
    print("MISCLASSIFIED QUERIES")
    print("=" * 85)

    if errors:
        for query, expected, predicted in errors:
            print(f"\nQuery: {query}")
            print(f"Expected: {expected}")
            print(f"Predicted: {predicted}")
    else:
        print("No misclassifications.")

    print("\nHELD-OUT EVALUATION COMPLETED")
    print("These examples were designed separately from the V2 development cases.")


if __name__ == "__main__":
    main()
