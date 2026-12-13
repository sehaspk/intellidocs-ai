
from rag.retriever import search_documents
from tests.test_responsibility_scope_classifier import classify_scope


TEST_CASES = [
    # Customer responsibility
    ("Who secures software installed on virtual machines?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who updates applications running inside cloud instances?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who patches software deployed on virtual machines?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who maintains the guest operating system on a cloud instance?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who protects applications running on customer workloads?",
     "CUSTOMER_RESPONSIBILITIES"),
    ("Who fixes vulnerabilities in software deployed by an organization?",
     "CUSTOMER_RESPONSIBILITIES"),

    # General technical questions — should not be classified as responsibility
    ("How do software updates improve virtual machine security?",
     "GENERAL"),
    ("What are common vulnerabilities in virtual machine software?",
     "GENERAL"),
    ("Why should applications receive regular security patches?",
     "GENERAL"),
    ("How does a guest operating system work?",
     "GENERAL"),
    ("What security risks affect software installed on virtual machines?",
     "GENERAL"),
    ("Explain the process of patching a virtual machine.",
     "GENERAL"),
]


def main():
    print("=" * 85)
    print("RESPONSIBILITY SCOPE CLASSIFIER - SOFTWARE SECURITY BOUNDARY TEST")
    print("=" * 85)

    correct = 0
    errors = []

    for query, expected in TEST_CASES:
        predicted = classify_scope(query)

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

    total = len(TEST_CASES)

    print("\n" + "=" * 85)
    print("BOUNDARY TEST RESULTS")
    print("=" * 85)
    print(f"Total: {total}")
    print(f"Correct: {correct}")
    print(f"Incorrect: {total - correct}")
    print(f"Accuracy: {correct / total * 100:.2f}%")

    print("\nERROR ANALYSIS")
    for query, expected, predicted in errors:
        print(f"\nQuery: {query}")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")

    print("\nBOUNDARY TEST COMPLETED")


if __name__ == "__main__":
    main()
