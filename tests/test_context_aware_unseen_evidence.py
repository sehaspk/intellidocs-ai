
import numpy as np

from rag.embedding_generator import generate_embeddings
from tests.test_context_aware_evidence_extraction import (
    load_target_pages,
    extract_context_aware_units,
)


# ============================================================
# CONFIGURATION
# ============================================================

DOCUMENT_ID = "case_study_diya"

THRESHOLDS = [0.45, 0.50, 0.55, 0.60]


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
# 2. UNSEEN PARAPHRASED QUESTIONS
# ============================================================

# These questions intentionally avoid simply repeating
# the original responsibility wording.

POSITIVE_CASES = [
    (
        "How can a company stop unauthorized people from accessing employee cloud accounts?",
        0,
    ),
    (
        "How should an organization ensure users receive only the access needed for their jobs?",
        1,
    ),
    (
        "Who must keep the software and operating systems running applications protected?",
        2,
    ),
    (
        "What should a business do to keep information handled by its applications safe?",
        3,
    ),
    (
        "Who establishes rules that restrict connections to resources in the cloud?",
        4,
    ),
    (
        "How can confidential customer information be made unreadable to unauthorized people?",
        5,
    ),
    (
        "What should a company do to identify suspicious behavior and act on security alerts?",
        6,
    ),
]


# ============================================================
# 3. HARD NEGATIVE QUESTIONS
# ============================================================

# These questions discuss related security topics but do not
# ask for one of the seven customer responsibility bullets.

NEGATIVE_CASES = [
    "What is the purpose of IAM in AWS?",
    "How does encryption at rest protect stored information?",
    "What does AWS CloudTrail record?",
    "Who maintains the physical data centers used by AWS?",
    "How does AWS manage its underlying cloud infrastructure?",
    "What is the purpose of network security groups?",
    "How do network ACLs differ from security groups?",
    "Why is multi-factor authentication important?",
    "How does an organization recover after a major system failure?",
    "What are the main requirements of ISO 27001?",
    "How can a company reduce its AWS monthly costs?",
    "What is the difference between an AWS region and an availability zone?",
]


# ============================================================
# 4. LOAD CUSTOMER RESPONSIBILITY EVIDENCE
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

    ordered_evidence = []

    for expected in EXPECTED_EVIDENCE:
        matches = [
            unit["evidence"]
            for unit in customer_units
            if expected.lower() in unit["evidence"].lower()
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Could not uniquely identify evidence: {expected}"
            )

        ordered_evidence.append(matches[0])

    return ordered_evidence


# ============================================================
# 5. COSINE SIMILARITY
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
# 6. RANK EVIDENCE FOR EACH QUESTION
# ============================================================

def rank_evidence(question_embedding, evidence_embeddings):
    scores = [
        cosine_similarity(question_embedding, evidence_embedding)
        for evidence_embedding in evidence_embeddings
    ]

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )

    return scores, ranked_indices


# ============================================================
# 7. MAIN EVALUATION
# ============================================================

def main():
    print("=" * 75)
    print("UNSEEN CONTEXT-AWARE EVIDENCE MATCHING EVALUATION")
    print("=" * 75)

    evidence_texts = load_customer_evidence()

    print(f"\nCustomer evidence units: {len(evidence_texts)}")

    print("\nREFERENCE EVIDENCE")

    for index, evidence in enumerate(evidence_texts, 1):
        print(f"C{index}: {evidence}")

    all_questions = (
        [question for question, _ in POSITIVE_CASES]
        + NEGATIVE_CASES
    )

    embedding_inputs = evidence_texts + all_questions

    embeddings = generate_embeddings(embedding_inputs)

    evidence_embeddings = embeddings[:len(evidence_texts)]

    question_embeddings = embeddings[len(evidence_texts):]

    # --------------------------------------------------------
    # POSITIVE QUESTIONS
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("UNSEEN POSITIVE QUESTION EVALUATION")
    print("=" * 75)

    positive_results = []

    reciprocal_ranks = []
    top1_correct = 0

    for index, (question, expected_index) in enumerate(
        POSITIVE_CASES
    ):
        scores, ranked_indices = rank_evidence(
            question_embeddings[index],
            evidence_embeddings,
        )

        predicted_index = ranked_indices[0]
        predicted_rank = ranked_indices.index(expected_index) + 1
        best_score = scores[predicted_index]

        correct = predicted_index == expected_index

        top1_correct += int(correct)
        reciprocal_ranks.append(1 / predicted_rank)

        positive_results.append({
            "question": question,
            "expected_index": expected_index,
            "predicted_index": predicted_index,
            "rank": predicted_rank,
            "best_score": best_score,
            "correct": correct,
        })

        print(f"\nQUESTION {index + 1}: {question}")
        print(f"Expected: C{expected_index + 1}")
        print(f"Top prediction: C{predicted_index + 1}")
        print(f"Correct evidence rank: {predicted_rank}")
        print(f"Top similarity: {best_score:.4f}")
        print(f"Result: {'PASS' if correct else 'FAIL'}")

        print("Top 3 evidence candidates:")

        for candidate_rank, candidate_index in enumerate(
            ranked_indices[:3],
            1,
        ):
            print(
                f"  {candidate_rank}. "
                f"C{candidate_index + 1} "
                f"({scores[candidate_index]:.4f})"
            )

    top1_accuracy = top1_correct / len(POSITIVE_CASES)
    mean_reciprocal_rank = float(np.mean(reciprocal_ranks))

    # --------------------------------------------------------
    # NEGATIVE QUESTIONS
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("HARD NEGATIVE QUESTION EVALUATION")
    print("=" * 75)

    negative_results = []

    negative_start = len(POSITIVE_CASES)

    for index, question in enumerate(NEGATIVE_CASES):
        embedding_index = negative_start + index

        scores, ranked_indices = rank_evidence(
            question_embeddings[embedding_index],
            evidence_embeddings,
        )

        best_index = ranked_indices[0]
        best_score = scores[best_index]

        negative_results.append({
            "question": question,
            "best_index": best_index,
            "best_score": best_score,
        })

        print(f"\nNEGATIVE {index + 1}: {question}")
        print(f"Closest evidence: C{best_index + 1}")
        print(f"Highest similarity: {best_score:.4f}")

    # --------------------------------------------------------
    # THRESHOLD ANALYSIS
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("SIMILARITY THRESHOLD ANALYSIS")
    print("=" * 75)

    print(
        f"\n{'Threshold':<12}"
        f"{'Accepted positives':<22}"
        f"{'Missed positives':<20}"
        f"{'False positives':<18}"
        f"{'Correct rejections':<20}"
    )

    for threshold in THRESHOLDS:
        accepted_positive = sum(
            result["best_score"] >= threshold
            for result in positive_results
        )

        missed_positive = (
            len(POSITIVE_CASES) - accepted_positive
        )

        false_positive = sum(
            result["best_score"] >= threshold
            for result in negative_results
        )

        correct_rejections = (
            len(NEGATIVE_CASES) - false_positive
        )

        print(
            f"{threshold:<12.2f}"
            f"{accepted_positive:<22}"
            f"{missed_positive:<20}"
            f"{false_positive:<18}"
            f"{correct_rejections:<20}"
        )

    # --------------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL EVALUATION")
    print("=" * 75)

    print(
        f"Top-1 accuracy: "
        f"{top1_correct}/{len(POSITIVE_CASES)} "
        f"({top1_accuracy * 100:.2f}%)"
    )

    print(f"Mean Reciprocal Rank: {mean_reciprocal_rank:.4f}")

    print(
        f"Positive questions: {len(POSITIVE_CASES)}"
    )

    print(
        f"Hard negative questions: {len(NEGATIVE_CASES)}"
    )

    print(
        "Note: Scope classification is deliberately excluded "
        "from this experiment."
    )

    print(
        "These results measure embedding behavior on this "
        "curated test set, not general performance across documents."
    )

    print("=" * 75)


if __name__ == "__main__":
    main()
