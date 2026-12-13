
from tests.test_context_aware_evidence_matching import (
    classify_question,
    SECTION_MAPPING,
)

from tests.test_context_aware_evidence_extraction import (
    load_target_pages,
    extract_context_aware_units,
)


# ============================================================
# 1. UNSEEN QUESTION TEST CASES
# ============================================================

print("=" * 75)
print("CONTEXT-AWARE UNSEEN QUESTION EVALUATION")
print("=" * 75)


POSITIVE_CASES = [
    {
        "query": "After migrating to AWS, which security duties remain with the organization?",
        "expected": "CUSTOMER_RESPONSIBILITIES",
    },
    {
        "query": "What must a company take responsibility for when using AWS services?",
        "expected": "CUSTOMER_RESPONSIBILITIES",
    },
    {
        "query": "Which parts of the cloud environment are maintained by the provider?",
        "expected": "AWS_RESPONSIBILITIES",
    },
    {
        "query": "Who looks after the physical facilities and underlying cloud hardware?",
        "expected": "AWS_RESPONSIBILITIES",
    },
    {
        "query": "Once a security alert is confirmed, what actions should the response team take?",
        "expected": "INCIDENT_RESPONSE",
    },
    {
        "query": "How should a company handle and recover from a cybersecurity event?",
        "expected": "INCIDENT_RESPONSE",
    },
    {
        "query": "How can staff learn to identify social engineering attempts?",
        "expected": "SECURITY_AWARENESS",
    },
    {
        "query": "What should employees know to avoid falling for fraudulent messages?",
        "expected": "SECURITY_AWARENESS",
    },
    {
        "query": "How can stored database records and backups be kept confidential?",
        "expected": "ENCRYPTION",
    },
    {
        "query": "What protects confidential information during network communication?",
        "expected": "ENCRYPTION",
    },
    {
        "query": "How can inbound and outbound traffic to cloud resources be controlled?",
        "expected": "NETWORK_SECURITY",
    },
    {
        "query": "Which mechanisms determine what network traffic is allowed or blocked?",
        "expected": "NETWORK_SECURITY",
    },
]


NEGATIVE_CASES = [
    "What is the difference between AWS EC2 and Lambda?",
    "How much does Amazon S3 storage cost?",
    "What is the purpose of an AWS availability zone?",
    "Explain the benefits of cloud computing.",
    "What does the ISO 27001 certification mean?",
    "How does AWS CloudTrail record API activity?",
    "What is the difference between SQL and NoSQL databases?",
    "How can an organization reduce its monthly cloud bill?",
]


AMBIGUOUS_CASES = [
    "Explain the AWS Shared Responsibility Model.",
    "Tell me about cloud security.",
    "What are the important security features in AWS?",
    "Explain how organizations manage security risks.",
    "What should a business know before adopting cloud services?",
]


# ============================================================
# 2. LOAD AND EXTRACT EVIDENCE CORRECTLY
# ============================================================

page_records = load_target_pages()

if not page_records:
    raise RuntimeError(
        "No target pages found in ChromaDB. "
        "Check the document ID and indexed document."
    )

evidence_units = []

for record in page_records:
    units = extract_context_aware_units(
        text=record["text"],
        page=record["page"],
        source=record["source"],
        document_id=record["document_id"],
    )

    evidence_units.extend(units)

print(f"\nPages loaded: {len(page_records)}")
print(f"Total evidence units loaded: {len(evidence_units)}")


# ============================================================
# 3. MATCH QUESTION TO EVIDENCE
# ============================================================

def get_selected_evidence(query):

    predicted_section = classify_question(query)

    if predicted_section is None:
        return None, []

    allowed_sections = SECTION_MAPPING.get(
        predicted_section,
        [],
    )

    selected = [
        unit
        for unit in evidence_units
        if unit.get("section_type") in allowed_sections
    ]

    return predicted_section, selected


# ============================================================
# 4. EVALUATE QUESTION GROUPS
# ============================================================

def evaluate_group(title, cases, group_type):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    passed = 0
    failed = 0

    for index, case in enumerate(cases, start=1):

        if isinstance(case, dict):
            query = case["query"]
            expected = case["expected"]
        else:
            query = case
            expected = None

        predicted, selected = get_selected_evidence(query)

        if group_type == "POSITIVE":
            success = (
                predicted == expected
                and len(selected) > 0
            )

        else:
            # Unrelated and ambiguous questions should not
            # automatically select a specific evidence section.
            success = (
                predicted is None
                and len(selected) == 0
            )

        if success:
            passed += 1
            status = "PASS"
        else:
            failed += 1
            status = "FAIL"

        print(f"\n{index}. {status}")
        print(f"Question: {query}")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")
        print(f"Selected evidence units: {len(selected)}")

        if group_type != "POSITIVE" and predicted is not None:
            print("WARNING: Possible false acceptance")

        if group_type == "POSITIVE" and predicted != expected:
            print("WARNING: Incorrect section classification")

    print(f"\n{title} RESULT: {passed}/{len(cases)} PASS")

    return passed, failed


# ============================================================
# 5. RUN EVALUATIONS
# ============================================================

positive_pass, positive_fail = evaluate_group(
    "UNSEEN RELEVANT QUESTIONS",
    POSITIVE_CASES,
    "POSITIVE",
)

negative_pass, negative_fail = evaluate_group(
    "UNSEEN UNRELATED QUESTIONS",
    NEGATIVE_CASES,
    "NEGATIVE",
)

ambiguous_pass, ambiguous_fail = evaluate_group(
    "AMBIGUOUS QUESTIONS",
    AMBIGUOUS_CASES,
    "AMBIGUOUS",
)


# ============================================================
# 6. FINAL RESULTS
# ============================================================

total_pass = (
    positive_pass
    + negative_pass
    + ambiguous_pass
)

total_cases = (
    len(POSITIVE_CASES)
    + len(NEGATIVE_CASES)
    + len(AMBIGUOUS_CASES)
)

total_fail = total_cases - total_pass

print("\n" + "=" * 75)
print("FINAL UNSEEN QUESTION EVALUATION")
print("=" * 75)

print(
    f"Relevant questions:  "
    f"{positive_pass}/{len(POSITIVE_CASES)}"
)

print(
    f"Unrelated questions:  "
    f"{negative_pass}/{len(NEGATIVE_CASES)}"
)

print(
    f"Ambiguous questions:  "
    f"{ambiguous_pass}/{len(AMBIGUOUS_CASES)}"
)

print("-" * 75)

print(f"TOTAL: {total_pass}/{total_cases}")
print(f"PASS RATE: {(total_pass / total_cases) * 100:.2f}%")
print(f"TOTAL FAILURES: {total_fail}")

print("\nIMPORTANT:")
print("This is a small independent evaluation set.")
print("Results do not establish general performance across all documents.")

print("=" * 75)
