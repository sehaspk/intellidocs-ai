
import re
import math
import numpy as np

from collections import Counter

from rag.embedding_generator import generate_embeddings


# ============================================================
# 1. REFERENCE CUSTOMER RESPONSIBILITY EVIDENCE
# ============================================================

EVIDENCE = [
    "Protect account credentials and identities.",
    "Configure IAM permissions correctly.",
    "Secure operating systems and applications where applicable.",
    "Protect application data.",
    "Configure network controls.",
    "Enable suitable encryption.",
    "Monitor activity and respond to security events."
]

EVIDENCE_IDS = [f"C{i + 1}" for i in range(len(EVIDENCE))]


# ============================================================
# 2. UNSEEN POSITIVE QUESTIONS
# ============================================================

POSITIVE_CASES = [
    {
        "question": (
            "How can a company stop unauthorized people "
            "from accessing employee cloud accounts?"
        ),
        "expected": "C1"
    },
    {
        "question": (
            "How should an organization ensure users receive "
            "only the access needed for their jobs?"
        ),
        "expected": "C2"
    },
    {
        "question": (
            "Who must keep the software and operating systems "
            "running applications protected?"
        ),
        "expected": "C3"
    },
    {
        "question": (
            "What should a business do to keep information "
            "handled by its applications safe?"
        ),
        "expected": "C4"
    },
    {
        "question": (
            "Who establishes rules that restrict connections "
            "to resources in the cloud?"
        ),
        "expected": "C5"
    },
    {
        "question": (
            "How can confidential customer information be made "
            "unreadable to unauthorized people?"
        ),
        "expected": "C6"
    },
    {
        "question": (
            "What should a company do to identify suspicious "
            "behavior and act on security alerts?"
        ),
        "expected": "C7"
    }
]


# ============================================================
# 3. HARD NEGATIVE QUESTIONS
# ============================================================

NEGATIVE_QUESTIONS = [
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
    "What is the difference between an AWS region and an availability zone?"
]


# ============================================================
# 4. LEXICAL MATCHING CONFIGURATION
# ============================================================

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "do", "does", "did",
    "how", "what", "who", "why", "when", "where",
    "can", "could", "should", "would", "must",
    "may", "might", "will", "shall",
    "and", "or", "but", "if", "then",
    "to", "of", "in", "on", "at", "by", "for",
    "from", "with", "as", "into", "about",
    "it", "its", "their", "they", "them",
    "this", "that", "these", "those",
    "we", "you", "your", "our",
    "company", "business"
}


def normalize_token(token):
    """Apply light suffix normalization."""

    token = token.lower()

    if len(token) > 5 and token.endswith("ies"):
        token = token[:-3] + "y"

    elif len(token) > 6 and token.endswith("ing"):
        token = token[:-3]

    elif len(token) > 5 and token.endswith("ed"):
        token = token[:-2]

    elif len(token) > 4 and token.endswith("s"):
        token = token[:-1]

    return token


def tokenize(text):
    """Extract normalized, meaningful tokens."""

    raw_tokens = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

    tokens = []

    for token in raw_tokens:
        token = normalize_token(token)

        if token and token not in STOP_WORDS:
            tokens.append(token)

    return tokens


# ============================================================
# 5. IDF-WEIGHTED LEXICAL COVERAGE
# ============================================================

def build_idf(evidence_documents):
    """Calculate inverse document frequency over evidence units."""

    document_tokens = [
        set(tokenize(document))
        for document in evidence_documents
    ]

    document_frequency = Counter()

    for tokens in document_tokens:
        for token in tokens:
            document_frequency[token] += 1

    total_documents = len(evidence_documents)

    idf = {}

    for token, frequency in document_frequency.items():
        idf[token] = (
            math.log(
                (total_documents + 1) / (frequency + 1)
            ) + 1
        )

    return document_tokens, idf


def calculate_lexical_coverage(
    question,
    evidence_documents,
    document_tokens,
    idf
):
    """
    Measure the proportion of question-term IDF weight
    that overlaps with each evidence unit.

    Terms absent from the evidence collection remain in
    the denominator, so unrelated wording is not ignored.
    """

    query_tokens = set(tokenize(question))

    if not query_tokens:
        return np.zeros(len(evidence_documents))

    total_query_weight = sum(
        idf.get(token, math.log(len(evidence_documents) + 1) + 1)
        for token in query_tokens
    )

    if total_query_weight == 0:
        return np.zeros(len(evidence_documents))

    scores = []

    for tokens in document_tokens:
        overlap = query_tokens.intersection(tokens)

        matched_weight = sum(
            idf.get(token, math.log(len(evidence_documents) + 1) + 1)
            for token in overlap
        )

        scores.append(matched_weight / total_query_weight)

    return np.array(scores, dtype=float)


# ============================================================
# 6. SEMANTIC EMBEDDING MATCHING
# ============================================================

def normalize_vectors(vectors):
    vectors = np.asarray(vectors, dtype=float)

    if vectors.ndim != 2:
        raise ValueError("Expected a two-dimensional embedding array.")

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12

    return vectors / norms


def calculate_semantic_scores(
    question_embedding,
    evidence_embeddings
):
    return evidence_embeddings @ question_embedding


# ============================================================
# 7. METRICS AND RANKING
# ============================================================

CONFIGURATIONS = [
    {
        "name": "SEMANTIC_ONLY",
        "semantic_weight": 1.00,
        "lexical_weight": 0.00
    },
    {
        "name": "SEMANTIC_HEAVY",
        "semantic_weight": 0.75,
        "lexical_weight": 0.25
    },
    {
        "name": "BALANCED",
        "semantic_weight": 0.50,
        "lexical_weight": 0.50
    },
    {
        "name": "LEXICAL_HEAVY",
        "semantic_weight": 0.25,
        "lexical_weight": 0.75
    },
    {
        "name": "LEXICAL_ONLY",
        "semantic_weight": 0.00,
        "lexical_weight": 1.00
    }
]


def rank_evidence(
    semantic_scores,
    lexical_scores,
    semantic_weight,
    lexical_weight
):
    combined_scores = (
        semantic_weight * semantic_scores
        + lexical_weight * lexical_scores
    )

    ranked_indices = sorted(
        range(len(EVIDENCE)),
        key=lambda index: (
            combined_scores[index],
            semantic_scores[index] if semantic_weight > 0 else 0,
            -index
        ),
        reverse=True
    )

    return combined_scores, ranked_indices


def calculate_positive_metrics(results):
    correct_top1 = 0
    reciprocal_ranks = []

    for result in results:
        expected_index = EVIDENCE_IDS.index(result["expected"])
        ranked_indices = result["ranked_indices"]

        rank = ranked_indices.index(expected_index) + 1

        if rank == 1:
            correct_top1 += 1

        reciprocal_ranks.append(1 / rank)

    accuracy = correct_top1 / len(results)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

    return accuracy, mrr


# ============================================================
# 8. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 75)
    print("HYBRID SEMANTIC + LEXICAL EVIDENCE MATCHING")
    print("=" * 75)

    print(f"\nEvidence units: {len(EVIDENCE)}")
    print(f"Positive questions: {len(POSITIVE_CASES)}")
    print(f"Hard negative questions: {len(NEGATIVE_QUESTIONS)}")

    # Prepare lexical evidence representation.
    document_tokens, idf = build_idf(EVIDENCE)

    # Generate embeddings in one batch.
    all_questions = (
        [case["question"] for case in POSITIVE_CASES]
        + NEGATIVE_QUESTIONS
    )

    all_texts = EVIDENCE + all_questions

    print("\nGenerating embeddings...")

    all_embeddings = generate_embeddings(all_texts)
    all_embeddings = normalize_vectors(all_embeddings)

    evidence_embeddings = all_embeddings[:len(EVIDENCE)]
    question_embeddings = all_embeddings[len(EVIDENCE):]

    positive_embeddings = question_embeddings[
        :len(POSITIVE_CASES)
    ]

    negative_embeddings = question_embeddings[
        len(POSITIVE_CASES):
    ]

    print("Embeddings generated successfully.")

    # Precompute all scores.
    positive_scores = []

    for index, case in enumerate(POSITIVE_CASES):

        question = case["question"]

        semantic_scores = calculate_semantic_scores(
            positive_embeddings[index],
            evidence_embeddings
        )

        lexical_scores = calculate_lexical_coverage(
            question,
            EVIDENCE,
            document_tokens,
            idf
        )

        positive_scores.append({
            "question": question,
            "expected": case["expected"],
            "semantic": semantic_scores,
            "lexical": lexical_scores
        })

    negative_scores = []

    for index, question in enumerate(NEGATIVE_QUESTIONS):

        semantic_scores = calculate_semantic_scores(
            negative_embeddings[index],
            evidence_embeddings
        )

        lexical_scores = calculate_lexical_coverage(
            question,
            EVIDENCE,
            document_tokens,
            idf
        )

        negative_scores.append({
            "question": question,
            "semantic": semantic_scores,
            "lexical": lexical_scores
        })

    # Evaluate every weighting configuration.
    for config in CONFIGURATIONS:

        name = config["name"]
        sw = config["semantic_weight"]
        lw = config["lexical_weight"]

        print("\n" + "=" * 75)
        print(f"CONFIGURATION: {name}")
        print(f"Semantic weight: {sw:.2f}")
        print(f"Lexical weight:  {lw:.2f}")
        print("=" * 75)

        current_positive_results = []

        print("\nPOSITIVE QUESTION RESULTS")

        for index, item in enumerate(positive_scores):

            combined, ranking = rank_evidence(
                item["semantic"],
                item["lexical"],
                sw,
                lw
            )

            expected_index = EVIDENCE_IDS.index(item["expected"])
            expected_rank = ranking.index(expected_index) + 1
            top_index = ranking[0]

            current_positive_results.append({
                "expected": item["expected"],
                "ranked_indices": ranking
            })

            result = (
                "PASS" if top_index == expected_index else "FAIL"
            )

            print(f"\nQ{index + 1}: {item['question']}")
            print(f"Expected: {item['expected']}")
            print(f"Predicted: {EVIDENCE_IDS[top_index]}")
            print(f"Correct evidence rank: {expected_rank}")
            print(f"Semantic score: {item['semantic'][top_index]:.4f}")
            print(f"Lexical coverage: {item['lexical'][top_index]:.4f}")
            print(f"Combined score: {combined[top_index]:.4f}")
            print(f"Result: {result}")

        accuracy, mrr = calculate_positive_metrics(
            current_positive_results
        )

        print("\nPOSITIVE METRICS")
        print(f"Top-1 accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
        print(f"Mean Reciprocal Rank: {mrr:.4f}")

        # Evaluate negative questions.
        current_negative_results = []

        print("\nHARD NEGATIVE RESULTS")

        for index, item in enumerate(negative_scores):

            combined, ranking = rank_evidence(
                item["semantic"],
                item["lexical"],
                sw,
                lw
            )

            top_index = ranking[0]

            current_negative_results.append({
                "question": item["question"],
                "top_index": top_index,
                "top_score": combined[top_index]
            })

            print(
                f"\nN{index + 1}: {item['question']}"
            )
            print(
                f"Closest evidence: {EVIDENCE_IDS[top_index]}"
            )
            print(
                f"Semantic score: {item['semantic'][top_index]:.4f}"
            )
            print(
                f"Lexical coverage: {item['lexical'][top_index]:.4f}"
            )
            print(
                f"Combined score: {combined[top_index]:.4f}"
            )

        # Examine score thresholds.
        print("\nTHRESHOLD ANALYSIS")
        print(
            "Threshold  Accepted+correct  Accepted+wrong  "
            "Missed positives  False positives  Correct rejections"
        )

        thresholds = [
            0.25, 0.30, 0.35, 0.40,
            0.45, 0.50, 0.55, 0.60
        ]

        for threshold in thresholds:

            accepted_correct = 0
            accepted_wrong = 0
            missed_positives = 0

            for result in current_positive_results:
                ranked_indices = result["ranked_indices"]
                expected_index = EVIDENCE_IDS.index(
                    result["expected"]
                )

                combined, _ = rank_evidence(
                    positive_scores[
                        current_positive_results.index(result)
                    ]["semantic"],
                    positive_scores[
                        current_positive_results.index(result)
                    ]["lexical"],
                    sw,
                    lw
                )

                top_index = ranked_indices[0]
                top_score = combined[top_index]

                if top_score >= threshold:
                    if top_index == expected_index:
                        accepted_correct += 1
                    else:
                        accepted_wrong += 1
                else:
                    missed_positives += 1

            false_positives = sum(
                result["top_score"] >= threshold
                for result in current_negative_results
            )

            correct_rejections = (
                len(current_negative_results) - false_positives
            )

            print(
                f"{threshold:<11.2f}"
                f"{accepted_correct:<19}"
                f"{accepted_wrong:<17}"
                f"{missed_positives:<19}"
                f"{false_positives:<18}"
                f"{correct_rejections}"
            )

        # Save metrics for final comparison.
        config["accuracy"] = accuracy
        config["mrr"] = mrr

    # Final comparison.
    print("\n" + "=" * 75)
    print("FINAL CONFIGURATION COMPARISON")
    print("=" * 75)

    print(
        f"{'Configuration':<20}"
        f"{'Top-1 Accuracy':<20}"
        f"{'MRR':<12}"
    )

    for config in CONFIGURATIONS:
        print(
            f"{config['name']:<20}"
            f"{config['accuracy'] * 100:>6.2f}%{'':<13}"
            f"{config['mrr']:.4f}"
        )

    print("\n" + "=" * 75)
    print("EXPERIMENT COMPLETE")
    print("=" * 75)

    print(
        "Note: This is a small curated matching experiment. "
        "It does not establish general performance across documents."
    )


if __name__ == "__main__":
    main()
