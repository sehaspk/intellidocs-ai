
from collections import Counter

from tests.test_query_router_robustness_v3 import is_responsibility_query


TEST_CASES = [
    # New responsibility questions: positive
    ("Under AWS shared responsibility, what security tasks remain with us?", True),
    ("Which cloud security controls are we expected to configure?", True),
    ("Who takes care of IAM configuration on the customer side?", True),
    ("Does the customer or AWS secure the guest operating system?", True),
    ("Which security obligations remain with an AWS account owner?", True),
    ("What am I accountable for after provisioning an EC2 instance?", True),
    ("Who must patch applications running on our instances?", True),
    ("Which parts of the AWS environment do we have to harden?", True),
    ("Is protecting stored application data our job or AWS's?", True),
    ("What security work is delegated to the tenant?", True),
    ("Which tasks must the cloud tenant perform?", True),
    ("Who owns identity and access configuration in this model?", True),
    ("What's on my side of the AWS security boundary?", True),
    ("Which security responsibilities stay with the organization using AWS?", True),
    ("What do we need to configure after AWS provides infrastructure?", True),
    ("Who is accountable for data encryption settings in our AWS account?", True),
    ("Does AWS or the account holder manage IAM policies?", True),
    ("List the security duties assigned to the service consumer.", True),
    ("Which controls are our responsibility rather than AWS's?", True),
    ("Who secures the software we deploy to AWS?", True),

    # Challenging negative questions
    ("Who is responsible for AWS data centers?", False),
    ("Who is responsible for AWS service availability?", False),
    ("Who maintains the physical AWS infrastructure?", False),
    ("What does AWS manage for its customers?", False),
    ("How do AWS customers enable MFA?", False),
    ("Which IAM permissions should customers use?", False),
    ("Are AWS customers billed for CloudTrail?", False),
    ("How do customers upload documents to S3?", False),
    ("What security features are available in AWS?", False),
    ("How does AWS protect its physical infrastructure?", False),
    ("Can customers configure a VPC?", False),
    ("What is the difference between IAM roles and policies?", False),
    ("How does AWS KMS generate encryption keys?", False),
    ("Which AWS services detect suspicious activity?", False),
    ("What happens when an EC2 instance fails?", False),
    ("How do customers create an AWS account?", False),
    ("What are the pricing options for AWS security services?", False),
    ("Does AWS provide automatic backups?", False),
    ("How can I contact AWS technical support?", False),
    ("What is the AWS shared responsibility model?", False),
]


def main():
    print("\nQUERY ROUTER HELD-OUT EVALUATION")
    print("=" * 90)

    results = []

    for index, (query, expected) in enumerate(TEST_CASES, start=1):
        predicted = is_responsibility_query(query)

        if predicted and expected:
            outcome = "TRUE_POSITIVE"
        elif predicted and not expected:
            outcome = "FALSE_POSITIVE"
        elif not predicted and expected:
            outcome = "FALSE_NEGATIVE"
        else:
            outcome = "TRUE_NEGATIVE"

        results.append({
            "query": query,
            "expected": expected,
            "predicted": predicted,
            "outcome": outcome,
        })

        print(f"\n{index}. {query}")
        print(f"   Expected:  {expected}")
        print(f"   Predicted: {predicted}")
        print(f"   Result:    {outcome}")

    counts = Counter(row["outcome"] for row in results)

    tp = counts["TRUE_POSITIVE"]
    fp = counts["FALSE_POSITIVE"]
    tn = counts["TRUE_NEGATIVE"]
    fn = counts["FALSE_NEGATIVE"]

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    accuracy = (tp + tn) / len(results)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print("\n" + "=" * 90)
    print("HELD-OUT CONFUSION MATRIX")
    print("=" * 90)
    print(f"Total queries:   {len(results)}")
    print(f"True positives:  {tp}")
    print(f"False positives: {fp}")
    print(f"True negatives:  {tn}")
    print(f"False negatives: {fn}")

    print("\nHELD-OUT METRICS")
    print("-" * 50)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 score:  {f1:.4f}")

    print("\nMISCLASSIFIED QUERIES")
    print("-" * 50)

    errors = [row for row in results if row["expected"] != row["predicted"]]

    if not errors:
        print("No classification errors in this test set.")
    else:
        for row in errors:
            print(f"\n{row['outcome']}: {row['query']}")

    print("\n" + "=" * 90)
    print("HELD-OUT EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
