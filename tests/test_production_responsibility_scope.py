
from rag.responsibility_scope import classify_scope, reformulate_query


TEST_CASES = [
    # Customer responsibilities
    ("Who protects AWS account credentials?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who configures IAM permissions?", "CUSTOMER_RESPONSIBILITIES"),
    ("What must organizations configure themselves in AWS?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who maintains the guest operating system?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who fixes vulnerabilities in software deployed by an organization?", "CUSTOMER_RESPONSIBILITIES"),

    # AWS responsibilities
    ("Who protects AWS data centers?", "AWS_RESPONSIBILITIES"),
    ("Who maintains the physical host infrastructure?", "AWS_RESPONSIBILITIES"),
    ("Who manages the hardware in AWS facilities?", "AWS_RESPONSIBILITIES"),

    # General technical questions
    ("What is multi-factor authentication?", "GENERAL"),
    ("How does encryption work?", "GENERAL"),
    ("What is an IAM policy?", "GENERAL"),
    ("How does a DDoS attack work?", "GENERAL"),
]


def main():
    print("=" * 85)
    print("PRODUCTION RESPONSIBILITY SCOPE INTEGRATION TEST")
    print("=" * 85)

    passed = 0

    for query, expected in TEST_CASES:
        predicted = classify_scope(query)
        success = predicted == expected

        if success:
            passed += 1

        print(f"\n{'PASS' if success else 'FAIL'}")
        print(f"Query:    {query}")
        print(f"Expected: {expected}")
        print(f"Predicted:{predicted}")

    print("\n" + "=" * 85)
    print(f"RESULT: {passed}/{len(TEST_CASES)}")
    print(f"ACCURACY: {passed / len(TEST_CASES) * 100:.2f}%")

    print("\nREFORMULATION CHECK")
    print("-" * 85)

    examples = [
        "Who configures IAM permissions?",
        "Who protects AWS data centers?",
        "What is multi-factor authentication?",
    ]

    for query in examples:
        print(f"\nOriginal:      {query}")
        print(f"Reformulated:  {reformulate_query(query)}")

    print("\nTEST COMPLETED")


if __name__ == "__main__":
    main()
