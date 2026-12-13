
import csv
import re
from pathlib import Path

import ollama
from sentence_transformers import CrossEncoder

from rag.retriever import search_documents


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "qwen2.5:1.5b"

NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

DOCUMENT_ID = "case_study_diya"

QUESTION = (
    "What are the responsibilities of AWS customers?"
)

TOP_K = 5

ENTAILMENT_THRESHOLD = 0.70
CONTRADICTION_THRESHOLD = 0.70

OUTPUT_FILE = Path(
    "reports/nli_citation_sentence_level.csv"
)

CONTRADICTION_INDEX = 0
ENTAILMENT_INDEX = 1
NEUTRAL_INDEX = 2


# ============================================================
# ANSWER GENERATION
# ============================================================

def generate_uncited_answer(question, evidence):

    context_parts = []

    for item in evidence:

        context_parts.append(
            f"[{item['evidence_id']}]\n{item['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are IntelliDocs AI.

Answer the user's question using ONLY the supplied document evidence.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts.
3. Answer the exact question.
4. Include all important relevant information.
5. Use separate bullet points for separate factual statements.
6. Keep each bullet point focused on one responsibility.
7. If the evidence does not contain enough information, say so.
8. Do not generate citations or evidence IDs.

DOCUMENT EVIDENCE:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0
        }
    )

    return response["message"]["content"].strip()


# ============================================================
# CLAIM EXTRACTION
# ============================================================

def extract_claims(answer):

    if not answer:
        return []

    claims = []

    for line in answer.splitlines():

        line = line.strip()

        if not line:
            continue

        # Remove Markdown headings and bullet markers.
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^[-*•●▪◦]\s*", "", line)
        line = re.sub(r"^\d+[.)]\s*", "", line)

        if not line:
            continue

        # Ignore introductory headings.
        if line.endswith(":"):
            continue

        # Split multiple sentences.
        sentences = re.split(
            r"(?<=[.!?])\s+",
            line
        )

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            # Remove any accidental citation tokens.
            sentence = re.sub(
                r"\[E\d+\]",
                "",
                sentence
            ).strip()

            if len(sentence.split()) < 3:
                continue

            if sentence[-1] not in ".!?":
                sentence += "."

            # Convert responsibility fragments into
            # complete claims using their answer context.
            if re.match(
                r"^(protecting|configuring|securing|"
                r"enabling|monitoring|maintaining|"
                r"managing|implementing|ensuring|"
                r"responding|encrypting)\b",
                sentence,
                flags=re.IGNORECASE
            ):

                sentence = (
                    "AWS customers are responsible for "
                    + sentence[0].lower()
                    + sentence[1:]
                )

            claims.append(sentence)

    # Remove duplicates.
    unique_claims = []
    seen = set()

    for claim in claims:

        key = claim.lower().strip()

        if key not in seen:

            seen.add(key)
            unique_claims.append(claim)

    return unique_claims


# ============================================================
# EVIDENCE SEGMENTATION
# ============================================================

def split_evidence_into_sentences(evidence):

    segments = []

    for item in evidence:

        text = item["text"]

        # Detect whether this passage explicitly contains
        # a customer responsibilities section.
        customer_responsibility_section = bool(
            re.search(
                r"customer responsibilities",
                text,
                flags=re.IGNORECASE
            )
        )

        # Split extracted PDF text at common bullet symbols.
        parts = re.split(
            r"[•●▪◦]\s*",
            text
        )

        for part in parts:

            part = part.strip()

            if not part:
                continue

            # Remove page headers where possible.
            part = re.sub(
                r"^\d+\s+Cloud Security Management.*?\|\s*Page\s+\d+",
                "",
                part,
                flags=re.IGNORECASE
            ).strip()

            # Split remaining text into sentences.
            sentences = re.split(
                r"(?<=[.!?])\s+",
                part
            )

            for sentence in sentences:

                sentence = sentence.strip()

                if len(sentence.split()) < 3:
                    continue

                # Preserve section context for responsibility bullets.
                if (
                    customer_responsibility_section
                    and re.match(
                        r"^(protect|configure|secure|"
                        r"enable|monitor|maintain|manage|"
                        r"implement|ensure|respond|encrypt)\b",
                        sentence,
                        flags=re.IGNORECASE
                    )
                ):

                    sentence = (
                        "AWS customer responsibilities include: "
                        + sentence
                    )

                segments.append({
                    "evidence_id": item["evidence_id"],
                    "page": item["page"],
                    "source": item["source"],
                    "document_id": item["document_id"],
                    "evidence_text": sentence,
                })

    # Remove duplicate evidence sentences while preserving
    # the first occurrence and its original source metadata.
    unique_segments = []
    seen = set()

    for segment in segments:

        key = segment["evidence_text"].lower().strip()

        if key not in seen:

            seen.add(key)
            unique_segments.append(segment)

    return unique_segments


# ============================================================
# NLI COMPARISON
# ============================================================

def classify_pair(entailment, contradiction):

    if (
        entailment >= ENTAILMENT_THRESHOLD
        and entailment > contradiction
    ):

        return "SUPPORTING_EVIDENCE"

    if (
        contradiction >= CONTRADICTION_THRESHOLD
        and contradiction > entailment
    ):

        return "POTENTIAL_CONTRADICTION"

    return "UNCERTAIN"


# ============================================================
# CLAIM-LEVEL EVIDENCE ASSIGNMENT
# ============================================================

def evaluate_claims(model, claims, evidence_segments):

    all_results = []

    for claim_number, claim in enumerate(
        claims,
        start=1
    ):

        print("\n" + "=" * 85)
        print(f"CLAIM {claim_number}: {claim}")

        pairs = [
            (segment["evidence_text"], claim)
            for segment in evidence_segments
        ]

        predictions = model.predict(
            pairs,
            apply_softmax=True,
            show_progress_bar=False
        )

        claim_results = []

        for segment, scores in zip(
            evidence_segments,
            predictions
        ):

            scores = scores.tolist()

            contradiction = float(
                scores[CONTRADICTION_INDEX]
            )

            entailment = float(
                scores[ENTAILMENT_INDEX]
            )

            neutral = float(
                scores[NEUTRAL_INDEX]
            )

            pair_decision = classify_pair(
                entailment,
                contradiction
            )

            result = {
                "claim_number": claim_number,
                "claim": claim,

                "evidence_id": segment["evidence_id"],
                "page": segment["page"],
                "source": segment["source"],
                "document_id": segment["document_id"],

                "evidence_text": segment["evidence_text"],

                "entailment_score": entailment,
                "contradiction_score": contradiction,
                "neutral_score": neutral,

                "pair_decision": pair_decision,
            }

            claim_results.append(result)

        # Sort evidence by entailment score for inspection.
        ranked_results = sorted(
            claim_results,
            key=lambda item: item["entailment_score"],
            reverse=True
        )

        print("\nTOP 5 EVIDENCE SENTENCES:")

        for item in ranked_results[:5]:

            print(
                f"\n{item['evidence_id']} | "
                f"Page {item['page']} | "
                f"Entailment: {item['entailment_score']:.4f} | "
                f"Contradiction: {item['contradiction_score']:.4f} | "
                f"Neutral: {item['neutral_score']:.4f}"
            )

            print(item["evidence_text"])

            print(
                "Decision:",
                item["pair_decision"]
            )

        supporting = [
            item for item in claim_results
            if item["pair_decision"] == "SUPPORTING_EVIDENCE"
        ]

        contradicting = [
            item for item in claim_results
            if item["pair_decision"] == "POTENTIAL_CONTRADICTION"
        ]

        # Conservative aggregation.
        if supporting and contradicting:

            claim_decision = "MIXED_EVIDENCE_REVIEW"

        elif supporting:

            claim_decision = "CITATION_CANDIDATE"

        elif contradicting:

            claim_decision = "POTENTIAL_CONTRADICTION"

        else:

            claim_decision = "NO_CONFIDENT_EVIDENCE"

        print("\nCLAIM DECISION:", claim_decision)

        if claim_decision == "CITATION_CANDIDATE":

            print("Supporting citation candidates:")

            for item in supporting:

                print(
                    f"[{item['evidence_id']}] "
                    f"Page {item['page']} | "
                    f"Entailment {item['entailment_score']:.4f}"
                )

        else:

            print("No citation automatically assigned.")

        for item in claim_results:

            item["claim_decision"] = claim_decision

            item["assigned_citation"] = (
                item["evidence_id"]
                if (
                    item["pair_decision"] == "SUPPORTING_EVIDENCE"
                    and claim_decision == "CITATION_CANDIDATE"
                )
                else ""
            )

            all_results.append(item)

    return all_results


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nSENTENCE-LEVEL NLI CITATION EXPERIMENT")
    print("=" * 85)

    # --------------------------------------------------------
    # 1. Retrieve evidence
    # --------------------------------------------------------

    print("\nRetrieving document evidence...")

    retrieval = search_documents(
        QUESTION,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    documents = retrieval["documents"][0]
    metadatas = retrieval["metadatas"][0]

    evidence = []

    for index, document in enumerate(documents):

        metadata = metadatas[index] or {}

        evidence.append({
            "evidence_id": f"E{index + 1}",
            "page": metadata.get("page", ""),
            "source": metadata.get("source", ""),
            "document_id": metadata.get("document_id", ""),
            "text": document,
        })

    if not evidence:

        print("No evidence retrieved.")
        return

    print("Retrieved passages:", len(evidence))

    # --------------------------------------------------------
    # 2. Generate answer
    # --------------------------------------------------------

    print("\nGenerating answer...")

    answer = generate_uncited_answer(
        QUESTION,
        evidence
    )

    print("\nGENERATED ANSWER")
    print("=" * 85)
    print(answer)

    # --------------------------------------------------------
    # 3. Extract claims
    # --------------------------------------------------------

    claims = extract_claims(answer)

    print("\nExtracted claims:", len(claims))

    for index, claim in enumerate(claims, start=1):

        print(f"{index}. {claim}")

    if not claims:

        print("No claims extracted.")
        return

    # --------------------------------------------------------
    # 4. Segment evidence
    # --------------------------------------------------------

    print("\nSegmenting retrieved evidence...")

    evidence_segments = split_evidence_into_sentences(
        evidence
    )

    print(
        "Evidence sentences:",
        len(evidence_segments)
    )

    # --------------------------------------------------------
    # 5. Load NLI model
    # --------------------------------------------------------

    print("\nLoading NLI model...")

    nli_model = CrossEncoder(
        NLI_MODEL_NAME
    )

    print("NLI model loaded.")

    # --------------------------------------------------------
    # 6. Evaluate claims
    # --------------------------------------------------------

    print("\nComparing claims with evidence sentences...")

    results = evaluate_claims(
        nli_model,
        claims,
        evidence_segments
    )

    # --------------------------------------------------------
    # 7. Save CSV
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "claim_number",
        "claim",
        "evidence_id",
        "page",
        "source",
        "document_id",
        "evidence_text",
        "entailment_score",
        "contradiction_score",
        "neutral_score",
        "pair_decision",
        "claim_decision",
        "assigned_citation",
    ]

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------------
    # 8. Summary
    # --------------------------------------------------------

    print("\n" + "=" * 85)
    print("EXPERIMENT SUMMARY")
    print("=" * 85)

    unique_decisions = {}

    for item in results:

        unique_decisions[item["claim_number"]] = (
            item["claim_decision"]
        )

    summary = {}

    for decision in unique_decisions.values():

        summary[decision] = (
            summary.get(decision, 0) + 1
        )

    print("Claims:", len(claims))
    print("Evidence sentences:", len(evidence_segments))
    print("Total comparisons:", len(results))

    print("\nClaim decisions:")

    for decision, count in summary.items():

        print(f"{decision}: {count}")

    print("\nCSV saved:")
    print(OUTPUT_FILE)

    print("\nIMPORTANT:")
    print(
        "These are experimental NLI classifications, "
        "not verified citations or measured accuracy."
    )


if __name__ == "__main__":
    main()
