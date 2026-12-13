
import numpy as np

from rag.embedding_generator import generate_embeddings
from rag.responsibility_scope import classify_scope
from tests.test_context_aware_evidence_extraction import (
    load_target_pages,
    extract_context_aware_units,
)


# ============================================================
# CONFIGURATION
# ============================================================

DOCUMENT_ID = "case_study_diya"
SIMILARITY_THRESHOLD = 0.55


# ============================================================
# 1. EXPECTED CUSTOMER RESPONSIBILITY EVIDENCE
# ============================================================

EXPECTED_EVIDENCE = [
    "Protect account credentials and identities.",
    "Configure IAM permissions correctly.",
    "Secure operating systems and applications where applicable.",
    "Protect application data.",
    "Configure network controls.",
    "Enable suitable encryption.",
    "Monitor activity and respond to security events.",
]


# ============================================================
# 2. QUESTION-TO-EVIDENCE TEST CASES
# ============================================================

POSITIVE_CASES = [
    (
        "Which AWS customer responsibility covers protecting account credentials and identities?",
        0,
    ),
    (
        "Which AWS customer responsibility covers configuring IAM permissions correctly?",
        1,
    ),
    (
        "Which AWS customer responsibility covers securing operating systems and applications?",
        2,
    ),
    (
        "Which AWS customer responsibility covers protecting application data?",
        3,
    ),
    (
        "Which AWS customer responsibility covers configuring network controls?",
        4,
    ),
    (
        "Which AWS customer responsibility covers enabling suitable encryption?",
        5,
    ),
    (
        "Which AWS customer responsibility covers monitoring activity and responding to security events?",
        6,
    ),
]


# Hard negatives include questions that mention related
# security concepts but are not customer responsibility questions.

NEGATIVE_CASES = [
    "What is IAM and how does it work?",
    "Explain encryption at rest in cloud computing.",
    "How does AWS CloudTrail work?",
    "Who secures AWS physical data centers?",
    "Who manages underlying AWS cloud infrastructure?",
    "What is the purpose of network security controls?",
    "Explain security groups versus network ACLs.",
    "What is the purpose of MFA?",
    "How many AWS regions are available?",
    "What is the monthly cost of AWS services?",
    "How does disaster recovery work?",
    "What are ISO 27001 and SOC 2?",
    "What is the difference between EC2 and S3?",
]


# ============================================================
# 3. LOAD EVIDENCE FROM THE DOCUMENT
# ============================================================

def load_customer_evidence():
    records = load_target_pages()
    all_units = []

    for record in records:
        units = extract_context_aware_units(
            record["text"],
            record["page"],
            record["source"],
            record["document_id"],
        )

        all_units.extend(units)

    customer_units = [
        unit
        for unit in all_units
        if unit["section_type"] == "CUSTOMER_RESPONSIBILITIES"
    ]

    evidence_texts = [
        unit["evidence"]
        for unit in customer_units
    ]

    return customer_units, evidence_texts


# ============================================================
# 4. COSINE SIMILARITY
# ============================================================

def cosine_similarity(vector_a, vector_b):
    vector_a = np.asarray(vector_a)
    vector_b = np.asarray(vector_b)

    denominator = (
        np.linalg.norm(vector_a)
        * np.linalg.norm(vector_b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(vector_a, vector_b) / denominator
    )


# ============================================================
# 5. MAIN EVALUATION
# ============================================================

def main():
    print("=" * 75)
    print("CONTEXT-AWARE EVIDENCE-LEVEL PRECISION EVALUATION")
    print("=" * 75)

    customer_units, evidence_texts = load_customer_evidence()

    print(f"\nCustomer evidence units found: {len(evidence_texts)}")

    if len(evidence_texts) != len(EXPECTED_EVIDENCE):
        print("FAIL: Expected exactly seven customer responsibility units.")
        return

    # Match the expected evidence statements to the extracted units.
    ordered_evidence = []

    for expected in EXPECTED_EVIDENCE:
        matching = [
            unit
            for unit in customer_units
            if expected.lower() in unit["evidence"].lower()
        ]

        if len(matching) != 1:
            print(f"FAIL: Could not uniquely identify evidence: {expected}")
            return

        ordered_evidence.append(matching[0]["evidence"])

    print("\nEXTRACTED CUSTOMER RESPONSIBILITIES")

    for index, evidence in enumerate(ordered_evidence, 1):
        print(f"C{index}: {evidence}")

    # Generate embeddings for evidence and all test questions.
    all_questions = (
        [question for question, _ in POSITIVE_CASES]
        + NEGATIVE_CASES
    )

    embedding_inputs = ordered_evidence + all_questions

    embeddings = generate_embeddings(embedding_inputs)

    evidence_embeddings = embeddings[:len(ordered_evidence)]
    question_embeddings = embeddings[len(ordered_evidence):]

    # --------------------------------------------------------
    # POSITIVE EVALUATION
    # --------------------------------------------------------

    positive_passes = 0

    print("\n" + "=" * 75)
    print("POSITIVE EVIDENCE MATCHING")
    print("=" * 75)

    for index, (question, expected_index) in enumerate(POSITIVE_CASES):
        scope = classify_scope(question)

        similarities = [
            cosine_similarity(question_embeddings[index], evidence_vector)
            for evidence_vector in evidence_embeddings
        ]

        ranked_indices = sorted(
            range(len(similarities)),
            key=lambda item: similarities[item],
            reverse=True,
        )

        best_index = ranked_indices[0]
        best_score = similarities[best_index]

        passed = (
            scope == "CUSTOMER_RESPONSIBILITIES"
            and best_index == expected_index
            and best_score >= SIMILARITY_THRESHOLD
        )

        positive_passes += int(passed)

        print(f"\nQUESTION {index + 1}: {question}")
        print(f"Expected evidence: C{expected_index + 1}")
        print(f"Predicted evidence: C{best_index + 1}")
        print(f"Scope classification: {scope}")
        print(f"Similarity: {best_score:.4f}")
        print(f"Threshold: {SIMILARITY_THRESHOLD:.2f}")
        print(f"Result: {'PASS' if passed else 'FAIL'}")

    # --------------------------------------------------------
    # NEGATIVE EVALUATION
    # --------------------------------------------------------

    negative_passes = 0

    print("\n" + "=" * 75)
    print("HARD NEGATIVE REJECTION")
    print("=" * 75)

    negative_start = len(POSITIVE_CASES)

    for index, question in enumerate(NEGATIVE_CASES):
        embedding_index = negative_start + index

        scope = classify_scope(question)

        similarities = [
            cosine_similarity(
                question_embeddings[embedding_index],
                evidence_vector,
            )
            for evidence_vector in evidence_embeddings
        ]

        best_score = max(similarities)

        # The hybrid system must reject questions that do not
        # belong to the AWS customer responsibility scope.
        accepted = (
            scope == "CUSTOMER_RESPONSIBILITIES"
            and best_score >= SIMILARITY_THRESHOLD
        )

        passed = not accepted
        negative_passes += int(passed)

        print(f"\nNEGATIVE {index + 1}: {question}")
        print(f"Scope classification: {scope}")
        print(f"Highest similarity: {best_score:.4f}")
        print(f"Accepted: {accepted}")
        print(f"Result: {'PASS' if passed else 'FAIL'}")

    # --------------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------------

    total = len(POSITIVE_CASES) + len(NEGATIVE_CASES)
    total_passes = positive_passes + negative_passes

    print("\n" + "=" * 75)
    print("FINAL EVALUATION")
    print("=" * 75)

    print(
        f"Positive evidence matches: "
        f"{positive_passes}/{len(POSITIVE_CASES)}"
    )

    print(
        f"Negative rejections: "
        f"{negative_passes}/{len(NEGATIVE_CASES)}"
    )

    print(f"Total passed: {total_passes}/{total}")
    print(f"Pass rate: {total_passes / total * 100:.2f}%")

    print(
        f"Incorrect evidence matches: "
        f"{len(POSITIVE_CASES) - positive_passes}"
    )

    print(
        f"False acceptances: "
        f"{len(NEGATIVE_CASES) - negative_passes}"
    )

    print("=" * 75)


if __name__ == "__main__":
    main()
