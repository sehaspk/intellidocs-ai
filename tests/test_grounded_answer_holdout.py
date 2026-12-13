
from tests.test_deterministic_grounded_answer import (
    retrieve_evidence,
    generate_embeddings,
    match_evidence,
    generate_grounded_answer,
)


POSITIVE_CASES = [
    ("Which party must safeguard AWS account login details?", "C1"),
    ("Who is tasked with setting the correct IAM access rights?", "C2"),
    ("Who maintains the security of the operating systems running applications?", "C3"),
    ("Who is accountable for keeping application information secure?", "C4"),
    ("Who is responsible for setting up network protections?", "C5"),
    ("Who must apply appropriate encryption to data?", "C6"),
    ("Who tracks cloud activity and handles security incidents?", "C7"),
    ("Are customers expected to monitor activity and handle security events?", "C7"),
]

BROAD_CASES = [
    "List all duties assigned to AWS customers.",
    "Give me every security responsibility that belongs to the customer.",
    "What must an AWS customer take care of under shared responsibility?",
]

NEGATIVE_CASES = [
    "How does IAM control access to AWS resources?",
    "What encryption methods are available in cloud computing?",
    "Why are network security controls important?",
    "How does CloudTrail record account activity?",
    "What security measures protect AWS data centers?",
    "Who operates the physical AWS infrastructure?",
    "What is the difference between authentication and authorization?",
    "Explain the benefits of multi-factor authentication.",
]


def main():

    print("=" * 85)
    print("GROUNDED ANSWER HOLDOUT EVALUATION")
    print("=" * 85)

    evidence = retrieve_evidence()

    if len(evidence) != 7:
        print("FAIL: Expected seven evidence statements.")
        return

    embeddings = generate_embeddings(
        [item["claim"] for item in evidence]
    )

    positive_passed = 0
    broad_passed = 0
    negative_passed = 0
    citation_passed = 0

    print("\nINDIVIDUAL HOLDOUT QUESTIONS")

    for index, (query, expected) in enumerate(
        POSITIVE_CASES, start=1
    ):

        result = match_evidence(
            query, evidence, embeddings
        )

        selected = [
            item["id"] for item in result["matches"]
        ]

        passed = (
            result["accepted"]
            and selected == [expected]
        )

        if passed:
            positive_passed += 1

            answer = generate_grounded_answer(result)
            item = result["matches"][0]

            citation_valid = (
                item.get("source") == "Case_Study_Diya.pdf"
                and item.get("page") == 19
                and item.get("document_id") == "case_study_diya"
                and item["claim"] in answer
                and item["source"] in answer
                and f"Page {item['page']}" in answer
            )

            if citation_valid:
                citation_passed += 1

        else:
            citation_valid = False

        print(f"\nTEST {index}: {query}")
        print(f"Expected: {expected}")
        print(f"Selected: {selected}")
        print(f"Scope: {result['scope']}")
        print(f"Result: {'PASS' if passed else 'FAIL'}")

        if result.get("similarity") is not None:
            print(
                f"Similarity: {result['similarity']:.4f}"
            )

        if passed:
            print(
                f"Citation integrity: "
                f"{'PASS' if citation_valid else 'FAIL'}"
            )

    print("\nBROAD QUESTION HOLDOUTS")

    for index, query in enumerate(
        BROAD_CASES, start=1
    ):

        result = match_evidence(
            query, evidence, embeddings
        )

        selected = [
            item["id"] for item in result["matches"]
        ]

        expected = [f"C{i}" for i in range(1, 8)]

        passed = (
            result["accepted"]
            and selected == expected
        )

        if passed:
            broad_passed += 1

        print(f"\nTEST {index}: {query}")
        print(f"Selected: {selected}")
        print(f"Result: {'PASS' if passed else 'FAIL'}")

    print("\nHARD NEGATIVE QUESTIONS")

    for index, query in enumerate(
        NEGATIVE_CASES, start=1
    ):

        result = match_evidence(
            query, evidence, embeddings
        )

        passed = not result["accepted"]

        if passed:
            negative_passed += 1

        print(f"\nTEST {index}: {query}")
        print(f"Scope: {result['scope']}")
        print(f"Reason: {result['reason']}")
        print(f"Result: {'PASS' if passed else 'FAIL'}")

    total = (
        len(POSITIVE_CASES)
        + len(BROAD_CASES)
        + len(NEGATIVE_CASES)
    )

    passed_total = (
        positive_passed
        + broad_passed
        + negative_passed
    )

    print("\n" + "=" * 85)
    print("HOLDOUT RESULTS")
    print("=" * 85)

    print(
        f"Individual questions: "
        f"{positive_passed}/{len(POSITIVE_CASES)}"
    )

    print(
        f"Broad questions: "
        f"{broad_passed}/{len(BROAD_CASES)}"
    )

    print(
        f"Negative rejection: "
        f"{negative_passed}/{len(NEGATIVE_CASES)}"
    )

    print(
        f"Citation integrity: "
        f"{citation_passed}/{positive_passed} "
        f"accepted individual answers"
    )

    print(f"Overall: {passed_total}/{total}")

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
