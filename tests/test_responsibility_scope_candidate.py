
from rag.responsibility_scope import (
    normalize_query,
    matches_any,
    has_responsibility_intent,
    classify_scope,
    CUSTOMER_PARTY_PATTERNS,
    AWS_PARTY_PATTERNS,
    AWS_DOMAIN_PATTERNS,
    CUSTOMER_DOMAIN_PATTERNS,
    COMPARISON_PATTERNS,
)


EXTRA_INTENT_PATTERNS = [
    r"\bmust safeguard\b",
    r"\bmust take care of\b",
    r"\bresponsible for setting up\b",
    r"\bwhich party must\b",
    r"\bwho must\b",
]

EXTRA_CUSTOMER_DOMAIN_PATTERNS = [
    r"\baccount login details\b",
    r"\blogin details\b",
    r"\bnetwork protections?\b",
]

BROAD_REQUEST_PATTERNS = [
    r"\blist all .* duties\b",
    r"\blist .* responsibilities\b",
    r"\blist all .* assigned to .* customers?\b",
    r"\ball .* responsibilities\b",
    r"\bevery .* responsibility\b",
    r"\bevery .* duties\b",
    r"\bwhat must .* take care of\b",
    r"\bwhat .* responsible for under shared responsibility\b",
]


POSITIVE_CASES = [
    "Which party must safeguard AWS account login details?",
    "Who is tasked with setting the correct IAM access rights?",
    "Who maintains the security of the operating systems running applications?",
    "Who is accountable for keeping application information secure?",
    "Who is responsible for setting up network protections?",
    "Who must apply appropriate encryption to data?",
    "Who tracks cloud activity and handles security incidents?",
    "Are customers expected to monitor activity and handle security events?",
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
    "What is the difference between authentication and authorization?",
    "Explain the benefits of multi-factor authentication.",
    "What is the AWS pricing model?",
    "Which AWS regions are available?",
    "What is the difference between EC2 and S3?",
    "What are ISO 27001 and SOC 2?",
    "How does AWS calculate monthly service costs?",
]

AWS_CASES = [
    "Who operates the physical AWS infrastructure?",
]


def classify_scope_candidate(query):

    text = normalize_query(query)

    if not text:
        return "GENERAL"

    if matches_any(text, COMPARISON_PATTERNS):
        return "GENERAL"

    # Preserve existing production classifier decisions.
    original_scope = classify_scope(query)

    if original_scope != "GENERAL":
        return original_scope

    broad_request = matches_any(
        text,
        BROAD_REQUEST_PATTERNS
    )

    responsibility_intent = (
        has_responsibility_intent(text)
        or matches_any(text, EXTRA_INTENT_PATTERNS)
        or broad_request
    )

    if not responsibility_intent:
        return "GENERAL"

    customer_party = matches_any(
        text,
        CUSTOMER_PARTY_PATTERNS
    )

    aws_party = matches_any(
        text,
        AWS_PARTY_PATTERNS
    )

    customer_domain = (
        matches_any(text, CUSTOMER_DOMAIN_PATTERNS)
        or matches_any(
            text,
            EXTRA_CUSTOMER_DOMAIN_PATTERNS
        )
    )

    aws_domain = matches_any(
        text,
        AWS_DOMAIN_PATTERNS
    )

    if customer_party and aws_party:
        return "GENERAL"

    if customer_domain and aws_domain:
        return "GENERAL"

    if customer_party:
        return "CUSTOMER_RESPONSIBILITIES"

    if aws_party:
        return "AWS_RESPONSIBILITIES"

    if customer_domain:
        return "CUSTOMER_RESPONSIBILITIES"

    if aws_domain:
        return "AWS_RESPONSIBILITIES"

    return "GENERAL"


def evaluate_group(title, questions, expected_scope):

    passed = 0

    print("\n" + "=" * 85)
    print(title)
    print("=" * 85)

    for index, query in enumerate(questions, start=1):

        predicted = classify_scope_candidate(query)

        success = predicted == expected_scope

        if success:
            passed += 1

        print(f"\nTEST {index}: {query}")
        print(f"Expected: {expected_scope}")
        print(f"Predicted: {predicted}")
        print(f"Result: {'PASS' if success else 'FAIL'}")

    return passed


def main():

    print("=" * 85)
    print("RESPONSIBILITY SCOPE CANDIDATE EVALUATION")
    print("=" * 85)

    positive_passed = evaluate_group(
        "INDIVIDUAL CUSTOMER RESPONSIBILITY QUESTIONS",
        POSITIVE_CASES,
        "CUSTOMER_RESPONSIBILITIES"
    )

    broad_passed = evaluate_group(
        "BROAD CUSTOMER RESPONSIBILITY QUESTIONS",
        BROAD_CASES,
        "CUSTOMER_RESPONSIBILITIES"
    )

    negative_passed = evaluate_group(
        "UNRELATED AND OUT-OF-SCOPE QUESTIONS",
        NEGATIVE_CASES,
        "GENERAL"
    )

    aws_passed = evaluate_group(
        "AWS RESPONSIBILITY QUESTIONS",
        AWS_CASES,
        "AWS_RESPONSIBILITIES"
    )

    total = (
        len(POSITIVE_CASES)
        + len(BROAD_CASES)
        + len(NEGATIVE_CASES)
        + len(AWS_CASES)
    )

    passed = (
        positive_passed
        + broad_passed
        + negative_passed
        + aws_passed
    )

    print("\n" + "=" * 85)
    print("FINAL RESULTS")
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
        f"General negative questions: "
        f"{negative_passed}/{len(NEGATIVE_CASES)}"
    )

    print(
        f"AWS responsibility questions: "
        f"{aws_passed}/{len(AWS_CASES)}"
    )

    print(f"\nOverall: {passed}/{total}")
    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
