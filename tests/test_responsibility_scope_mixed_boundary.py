
from tests.test_responsibility_scope_candidate import (
    classify_scope_candidate
)


TEST_CASES = [
    (
        "Who is responsible for security in the AWS shared responsibility model?",
        "GENERAL"
    ),
    (
        "What is the difference between AWS security and customer security?",
        "GENERAL"
    ),
    (
        "How do AWS and customers divide security responsibilities?",
        "GENERAL"
    ),
    (
        "Who secures the cloud infrastructure and customer applications?",
        "GENERAL"
    ),
    (
        "What does AWS secure, and what must customers secure?",
        "GENERAL"
    ),
    (
        "Who protects customer data stored in AWS data centers?",
        "GENERAL"
    ),
    (
        "Who manages AWS infrastructure?",
        "AWS_RESPONSIBILITIES"
    ),
    (
        "Who configures customer IAM permissions?",
        "CUSTOMER_RESPONSIBILITIES"
    ),
    (
        "Who protects application data?",
        "CUSTOMER_RESPONSIBILITIES"
    ),
    (
        "Who maintains physical AWS servers?",
        "AWS_RESPONSIBILITIES"
    ),
]


def main():

    print("=" * 85)
    print("MIXED RESPONSIBILITY BOUNDARY EVALUATION")
    print("=" * 85)

    passed = 0

    for index, (query, expected) in enumerate(
        TEST_CASES,
        start=1
    ):

        predicted = classify_scope_candidate(query)

        success = predicted == expected

        if success:
            passed += 1

        print(f"\nTEST {index}: {query}")
        print(f"Expected:  {expected}")
        print(f"Predicted: {predicted}")
        print(f"Result:    {'PASS' if success else 'FAIL'}")

    total = len(TEST_CASES)

    print("\n" + "=" * 85)
    print("FINAL RESULTS")
    print("=" * 85)

    print(f"Passed: {passed}/{total}")
    print(f"Failed: {total - passed}/{total}")
    print(f"Accuracy: {(passed / total) * 100:.2f}%")

    print("\nMIXED RESPONSIBILITY TEST COMPLETED")


if __name__ == "__main__":
    main()
