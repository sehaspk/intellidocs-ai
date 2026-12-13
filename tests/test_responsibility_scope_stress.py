
from collections import defaultdict

from tests.test_responsibility_scope_classifier import classify_scope


LABELS = [
    "CUSTOMER_RESPONSIBILITIES",
    "AWS_RESPONSIBILITIES",
    "GENERAL",
]


STRESS_CASES = [

    # ---------------------------------------------------------
    # CUSTOMER RESPONSIBILITIES WITHOUT EXPLICIT PARTY NAMES
    # ---------------------------------------------------------

    ("Who controls access to individual cloud resources?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who decides which users can enter an application?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who configures permissions for deployed workloads?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who protects credentials used by cloud applications?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who applies patches to operating systems running on instances?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who manages encryption settings for stored application information?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who investigates suspicious activity inside an account?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who configures network access rules for deployed resources?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who manages identity policies for application users?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who protects data processed by applications running in the cloud?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who monitors activity within deployed workloads?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who secures software installed on virtual machines?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who determines which accounts receive administrative access?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who configures firewall rules for cloud workloads?",
     "CUSTOMER_RESPONSIBILITIES"),

    ("Who responds to suspicious activity in an application environment?",
     "CUSTOMER_RESPONSIBILITIES"),


    # ---------------------------------------------------------
    # AWS RESPONSIBILITIES WITHOUT EXPLICIT AWS REFERENCES
    # ---------------------------------------------------------

    ("Who maintains the physical buildings containing cloud servers?",
     "AWS_RESPONSIBILITIES"),

    ("Who operates the facilities that host cloud infrastructure?",
     "AWS_RESPONSIBILITIES"),

    ("Who maintains the physical hardware beneath virtual machines?",
     "AWS_RESPONSIBILITIES"),

    ("Who secures the physical network supporting cloud services?",
     "AWS_RESPONSIBILITIES"),

    ("Who manages the virtualization layer beneath cloud instances?",
     "AWS_RESPONSIBILITIES"),

    ("Who maintains the server fleet in provider facilities?",
     "AWS_RESPONSIBILITIES"),

    ("Who operates the physical infrastructure of the cloud platform?",
     "AWS_RESPONSIBILITIES"),

    ("Who maintains power and cooling systems in data centers?",
     "AWS_RESPONSIBILITIES"),

    ("Who protects the hardware used to deliver cloud services?",
     "AWS_RESPONSIBILITIES"),

    ("Who maintains the host infrastructure beneath virtual machines?",
     "AWS_RESPONSIBILITIES"),

    ("Who secures the physical facilities used by a cloud provider?",
     "AWS_RESPONSIBILITIES"),

    ("Who manages the underlying computing hardware?",
     "AWS_RESPONSIBILITIES"),

    ("Who operates the data center infrastructure?",
     "AWS_RESPONSIBILITIES"),

    ("Who maintains the physical servers hosting cloud services?",
     "AWS_RESPONSIBILITIES"),

    ("Who protects the infrastructure layer of a cloud platform?",
     "AWS_RESPONSIBILITIES"),


    # ---------------------------------------------------------
    # GENERAL TECHNICAL QUESTIONS
    # ---------------------------------------------------------

    ("How does IAM control access to resources?",
     "GENERAL"),

    ("How does encryption protect stored information?",
     "GENERAL"),

    ("What are the advantages of multi-factor authentication?",
     "GENERAL"),

    ("How do network access rules work?",
     "GENERAL"),

    ("What is the purpose of monitoring cloud activity?",
     "GENERAL"),

    ("Explain how virtual machines operate.",
     "GENERAL"),

    ("What is the function of a physical data center?",
     "GENERAL"),

    ("How does virtualization work?",
     "GENERAL"),

    ("What are common application security risks?",
     "GENERAL"),

    ("Why is patch management important?",
     "GENERAL"),

    ("What is the difference between encryption at rest and in transit?",
     "GENERAL"),

    ("How do cloud providers protect their infrastructure?",
     "GENERAL"),

    ("What are the benefits of identity management?",
     "GENERAL"),

    ("Explain how firewalls filter network traffic.",
     "GENERAL"),

    ("What is the purpose of cloud security monitoring?",
     "GENERAL"),


    # ---------------------------------------------------------
    # AMBIGUOUS OR CROSS-PARTY QUESTIONS
    # ---------------------------------------------------------

    ("How are security responsibilities divided between AWS and customers?",
     "GENERAL"),

    ("Which security controls belong to AWS and which belong to customers?",
     "GENERAL"),

    ("Who is responsible for both physical infrastructure and application security?",
     "GENERAL"),

    ("Compare customer-managed security with provider-managed security.",
     "GENERAL"),

    ("How does AWS share security duties with organizations?",
     "GENERAL"),

    ("Which party handles security across the entire cloud environment?",
     "GENERAL"),

    ("What responsibilities are shared by the provider and tenant?",
     "GENERAL"),

    ("Who manages both infrastructure security and workload security?",
     "GENERAL"),

    ("Explain the difference between provider security and customer security.",
     "GENERAL"),

    ("Are application security and physical infrastructure security handled by the same party?",
     "GENERAL"),

    ("What is the relationship between customer security and provider security?",
     "GENERAL"),

    ("Which responsibilities are handled jointly by AWS and its customers?",
     "GENERAL"),

    ("How are infrastructure and application responsibilities separated?",
     "GENERAL"),

    ("What security duties belong to each side of the shared responsibility model?",
     "GENERAL"),

    ("Explain the division of duties between cloud tenants and providers.",
     "GENERAL"),
]


def calculate_metrics(confusion, label):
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

    return precision, recall, f1


def main():
    confusion = {
        label: defaultdict(int)
        for label in LABELS
    }

    errors = []
    correct = 0

    print("=" * 90)
    print("RESPONSIBILITY SCOPE CLASSIFIER V3 - REALISTIC STRESS TEST")
    print("=" * 90)

    for query, expected in STRESS_CASES:
        predicted = classify_scope(query)

        confusion[expected][predicted] += 1

        passed = predicted == expected

        if passed:
            correct += 1
            status = "PASS"
        else:
            status = "FAIL"
            errors.append((query, expected, predicted))

        print(f"\n{status}")
        print(f"Query: {query}")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")

    total = len(STRESS_CASES)

    print("\n" + "=" * 90)
    print("CONFUSION MATRIX")
    print("=" * 90)

    print(
        f"{'ACTUAL / PREDICTED':35}"
        f"{'CUSTOMER':15}"
        f"{'AWS':15}"
        f"{'GENERAL':15}"
    )

    for actual in LABELS:
        print(
            f"{actual:35}"
            f"{confusion[actual]['CUSTOMER_RESPONSIBILITIES']:<15}"
            f"{confusion[actual]['AWS_RESPONSIBILITIES']:<15}"
            f"{confusion[actual]['GENERAL']:<15}"
        )

    print("\n" + "=" * 90)
    print("OVERALL RESULTS")
    print("=" * 90)

    print(f"Total examples: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {len(errors)}")
    print(f"Accuracy: {correct / total:.2%}")

    print("\nCLASS-WISE METRICS")

    for label in LABELS:
        precision, recall, f1 = calculate_metrics(confusion, label)

        print(f"\n{label}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall: {recall:.2%}")
        print(f"F1: {f1:.2%}")

    print("\n" + "=" * 90)
    print("ERROR ANALYSIS")
    print("=" * 90)

    if errors:
        for query, expected, predicted in errors:
            print(f"\nQuery: {query}")
            print(f"Expected: {expected}")
            print(f"Predicted: {predicted}")
    else:
        print("No misclassifications.")

    print("\n" + "=" * 90)
    print("CATEGORY-WISE ACCURACY")
    print("=" * 90)

    categories = {
        "CUSTOMER WITHOUT PARTY NAME": STRESS_CASES[0:15],
        "AWS WITHOUT PARTY NAME": STRESS_CASES[15:30],
        "GENERAL TECHNICAL QUESTIONS": STRESS_CASES[30:45],
        "AMBIGUOUS / CROSS-PARTY QUESTIONS": STRESS_CASES[45:60],
    }

    for category, cases in categories.items():
        category_correct = sum(
            classify_scope(query) == expected
            for query, expected in cases
        )

        print(
            f"{category}: "
            f"{category_correct}/{len(cases)} "
            f"({category_correct / len(cases):.2%})"
        )

    print("\nSTRESS TEST COMPLETED")
    print("This is a separate manually constructed robustness evaluation.")


if __name__ == "__main__":
    main()
