
import csv
import re
from pathlib import Path
from collections import Counter, defaultdict

from sentence_transformers import CrossEncoder

from rag.retriever import search_documents
from rag.answer_generator import generate_answer


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

DOCUMENT_ID = "case_study_diya"
TOP_K = 5

NLI_THRESHOLD = 0.70

OUTPUT_FILE = Path("reports/nli_document_evaluation_detailed.csv")

EVALUATION_CASES = [
    "What are the responsibilities of AWS customers?",
    "IAM permissions",
    "MFA",
    "CloudTrail monitoring",
    "DDoS attacks",
    "How does AWS encryption protect sensitive data?",
    "How should organizations manage cryptographic keys?",
    "What network security controls does AWS provide?",
    "How do backups and disaster recovery protect cloud systems?",
    "What are the steps in incident response?",
    "What causes data breaches in cloud environments?",
    "What are ISO 27001 and SOC 2?",
    "How does security governance improve cloud security?",
    "How can organizations prevent phishing attacks?",
    "How should third-party cloud access be managed?",
]

LABELS = {
    0: "contradiction",
    1: "entailment",
    2: "neutral",
}


# ============================================================
# CLAIM EXTRACTION
# ============================================================

def extract_claims(answer):
    """
    Extract reasonably complete sentences from the generated answer.

    This is a simple heuristic, not a perfect factual-claim parser.
    """

    if not answer:
        return []

    cleaned_lines = []

    for line in answer.splitlines():

        line = line.strip()

        if not line:
            continue

        # Remove common Markdown heading and bullet markers.
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^[-*•]\s*", "", line)
        line = re.sub(r"^\d+[.)]\s*", "", line)

        # Ignore empty lines and heading-like fragments.
        if not line:
            continue

        if line.endswith(":"):
            continue

        # Ignore very short fragments.
        if len(line.split()) < 5:
            continue

        cleaned_lines.append(line)

    claims = []

    for line in cleaned_lines:

        # Split sentences while retaining their sentence-ending punctuation.
        sentences = re.split(r"(?<=[.!?])\s+", line)

        for sentence in sentences:

            sentence = sentence.strip()

            # Remove inline evidence references such as [E1].
            sentence = re.sub(r"\[E\d+\]", "", sentence).strip()

            if len(sentence.split()) < 5:
                continue

            # Skip incomplete fragments without sentence-ending punctuation.
            if sentence[-1] not in ".!?":
                continue

            claims.append(sentence)

    # Remove exact duplicates while preserving order.
    unique_claims = []
    seen = set()

    for claim in claims:

        normalized = claim.lower().strip()

        if normalized not in seen:
            seen.add(normalized)
            unique_claims.append(claim)

    return unique_claims


# ============================================================
# NLI PAIR CLASSIFICATION
# ============================================================

def classify_pair(entailment, contradiction):

    if (
        entailment >= NLI_THRESHOLD
        and entailment > contradiction
    ):
        return "SUPPORTED"

    if (
        contradiction >= NLI_THRESHOLD
        and contradiction > entailment
    ):
        return "POTENTIAL_CONTRADICTION"

    return "UNCERTAIN"


# ============================================================
# CLAIM-LEVEL AGGREGATION
# ============================================================

def aggregate_claim_results(pair_results):

    supporting_pairs = [
        item for item in pair_results
        if item["pair_prediction"] == "SUPPORTED"
    ]

    contradictory_pairs = [
        item for item in pair_results
        if item["pair_prediction"] == "POTENTIAL_CONTRADICTION"
    ]

    strongest_support = max(
        pair_results,
        key=lambda item: item["entailment_score"]
    )

    strongest_contradiction = max(
        pair_results,
        key=lambda item: item["contradiction_score"]
    )

    # Evidence passages disagree: do not automatically accept the claim.
    if supporting_pairs and contradictory_pairs:
        decision = "MIXED_EVIDENCE_REVIEW"

    elif supporting_pairs:
        decision = "SUPPORTED"

    elif contradictory_pairs:
        decision = "POTENTIAL_CONTRADICTION"

    else:
        decision = "UNCERTAIN"

    return {
        "claim_decision": decision,
        "strongest_support_page": strongest_support["evidence_page"],
        "strongest_support_score": strongest_support["entailment_score"],
        "strongest_contradiction_page": strongest_contradiction["evidence_page"],
        "strongest_contradiction_score": strongest_contradiction["contradiction_score"],
    }


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("\nCORRECTED DOCUMENT-LEVEL NLI EVALUATION")
    print("=" * 85)

    print("\nLoading NLI model...")

    model = CrossEncoder(MODEL_NAME)

    print("NLI model loaded.")

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    all_rows = []

    question_summary = []

    total_claims = 0
    total_pairs = 0

    for question_index, question in enumerate(
        EVALUATION_CASES,
        start=1
    ):

        print("\n" + "=" * 85)
        print(f"[{question_index}/{len(EVALUATION_CASES)}] {question}")

        try:

            # Retrieve the same five passages used by the answer generator.
            retrieval = search_documents(
                question,
                n_results=TOP_K,
                document_id=DOCUMENT_ID
            )

            documents = retrieval["documents"][0]
            metadatas = retrieval["metadatas"][0]

            evidence = []

            for index, document in enumerate(documents):

                metadata = metadatas[index]

                evidence.append({
                    "evidence_id": f"E{index + 1}",
                    "page": metadata.get("page", ""),
                    "source": metadata.get("source", ""),
                    "document_id": metadata.get("document_id", ""),
                    "text": document,
                })

            if not evidence:
                print("No evidence retrieved.")
                continue

            # Generate the answer using the existing production function.
            answer_result = generate_answer(
                question,
                document_id=DOCUMENT_ID
            )

            answer = answer_result.get("answer", "")

            claims = extract_claims(answer)

            if not claims:
                print("No complete claims extracted from the answer.")
                continue

            print(f"Retrieved passages: {len(evidence)}")
            print(f"Extracted claims: {len(claims)}")

            question_claim_decisions = Counter()

            for claim_index, claim in enumerate(
                claims,
                start=1
            ):

                print(f"\nClaim {claim_index}: {claim}")

                # Each claim is compared independently with every passage.
                pairs = [
                    (item["text"], claim)
                    for item in evidence
                ]

                predictions = model.predict(
                    pairs,
                    apply_softmax=True,
                    show_progress_bar=False
                )

                claim_pair_results = []

                for evidence_item, scores in zip(
                    evidence,
                    predictions
                ):

                    scores = scores.tolist()

                    contradiction_score = float(scores[0])
                    entailment_score = float(scores[1])
                    neutral_score = float(scores[2])

                    pair_prediction = classify_pair(
                        entailment_score,
                        contradiction_score
                    )

                    result = {
                        "question": question,
                        "claim_number": claim_index,
                        "claim": claim,

                        "evidence_id": evidence_item["evidence_id"],
                        "evidence_page": evidence_item["page"],
                        "evidence_source": evidence_item["source"],
                        "document_id": evidence_item["document_id"],
                        "evidence_text": evidence_item["text"],

                        "contradiction_score": contradiction_score,
                        "entailment_score": entailment_score,
                        "neutral_score": neutral_score,

                        "pair_prediction": pair_prediction,
                    }

                    claim_pair_results.append(result)

                    total_pairs += 1

                # Aggregate only after all individual comparisons are saved.
                aggregate = aggregate_claim_results(
                    claim_pair_results
                )

                question_claim_decisions[
                    aggregate["claim_decision"]
                ] += 1

                total_claims += 1

                print(
                    f"Claim decision: {aggregate['claim_decision']}"
                )

                print(
                    "Strongest support: "
                    f"Page {aggregate['strongest_support_page']} "
                    f"({aggregate['strongest_support_score']:.4f})"
                )

                print(
                    "Strongest contradiction: "
                    f"Page {aggregate['strongest_contradiction_page']} "
                    f"({aggregate['strongest_contradiction_score']:.4f})"
                )

                # Store every claim-evidence pair, including all three
                # probabilities from that exact comparison.
                for result in claim_pair_results:

                    result.update(aggregate)

                    all_rows.append(result)

            question_summary.append({
                "question": question,
                "claims": len(claims),
                "supported": question_claim_decisions["SUPPORTED"],
                "potential_contradiction": question_claim_decisions[
                    "POTENTIAL_CONTRADICTION"
                ],
                "mixed_evidence_review": question_claim_decisions[
                    "MIXED_EVIDENCE_REVIEW"
                ],
                "uncertain": question_claim_decisions["UNCERTAIN"],
            })

        except Exception as error:

            print(f"ERROR: {error}")

            question_summary.append({
                "question": question,
                "claims": 0,
                "supported": 0,
                "potential_contradiction": 0,
                "mixed_evidence_review": 0,
                "uncertain": 0,
            })

    # ========================================================
    # SAVE PAIR-LEVEL CSV
    # ========================================================

    fieldnames = [
        "question",
        "claim_number",
        "claim",
        "evidence_id",
        "evidence_page",
        "evidence_source",
        "document_id",
        "evidence_text",
        "contradiction_score",
        "entailment_score",
        "neutral_score",
        "pair_prediction",
        "claim_decision",
        "strongest_support_page",
        "strongest_support_score",
        "strongest_contradiction_page",
        "strongest_contradiction_score",
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_rows)

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 85)
    print("NLI EVALUATION SUMMARY")
    print("=" * 85)

    decision_counts = Counter()

    for row in question_summary:

        decision_counts["SUPPORTED"] += row["supported"]

        decision_counts["POTENTIAL_CONTRADICTION"] += (
            row["potential_contradiction"]
        )

        decision_counts["MIXED_EVIDENCE_REVIEW"] += (
            row["mixed_evidence_review"]
        )

        decision_counts["UNCERTAIN"] += row["uncertain"]

    print(f"\nQuestions evaluated: {len(question_summary)}")
    print(f"Claims extracted: {total_claims}")
    print(f"Claim-evidence comparisons: {total_pairs}")

    print("\nClaim-level decisions:")

    for decision in [
        "SUPPORTED",
        "POTENTIAL_CONTRADICTION",
        "MIXED_EVIDENCE_REVIEW",
        "UNCERTAIN",
    ]:

        print(
            f"{decision}: {decision_counts[decision]}"
        )

    print("\nPer-question summary:")

    for item in question_summary:

        print(f"\n{item['question']}")
        print(f"  Claims: {item['claims']}")
        print(f"  Supported: {item['supported']}")
        print(
            "  Potential contradictions: "
            f"{item['potential_contradiction']}"
        )
        print(
            "  Mixed evidence: "
            f"{item['mixed_evidence_review']}"
        )
        print(f"  Uncertain: {item['uncertain']}")

    print("\nCSV saved successfully:")
    print(OUTPUT_FILE)

    print("\nIMPORTANT:")
    print(
        "These are experimental NLI classifications, "
        "not measured accuracy or proof of factual correctness."
    )


if __name__ == "__main__":
    main()
