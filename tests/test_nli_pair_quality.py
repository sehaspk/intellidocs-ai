import csv
import re
from pathlib import Path

import ollama
from sentence_transformers import CrossEncoder

from rag.retriever import search_documents


MODEL_NAME = "qwen2.5:1.5b"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

DOCUMENT_ID = "case_study_diya"
QUESTION = "What are the responsibilities of AWS customers?"

OUTPUT_FILE = Path("reports/nli_pair_quality_comparison.csv")


def generate_uncited_answer():
    results = search_documents(
        QUESTION,
        n_results=5,
        document_id=DOCUMENT_ID
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context_parts = []

    for index, document in enumerate(documents, start=1):
        context_parts.append(
            f"[E{index}]\n{document}"
        )

    context = "\n\n".join(context_parts)

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using only the supplied document evidence. "
                    "Give a concise list of AWS customer responsibilities. "
                    "Do not invent information."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Question: {QUESTION}\n\n"
                    f"Document evidence:\n{context}"
                )
            }
        ],
        options={"temperature": 0}
    )

    answer = response["message"]["content"]

    return answer, documents, metadatas


def extract_claims(answer):
    claims = []

    for line in answer.splitlines():
        line = line.strip()

        line = re.sub(r"^[-*•]\s*", "", line)
        line = re.sub(r"^\d+[.)]\s*", "", line)

        if not line:
            continue

        line = line.strip()

        if len(line.split()) < 3:
            continue

        if line.lower().startswith("aws customers are responsible"):
            claims.append(line.rstrip(".") + ".")
            continue

        responsibility_verbs = (
            "protecting",
            "configuring",
            "securing",
            "protect",
            "configure",
            "secure",
            "enabling",
            "enable",
            "monitoring",
            "monitor",
        )

        if line.lower().startswith(responsibility_verbs):
            claims.append(
                "AWS customers are responsible for "
                + line[0].lower()
                + line[1:].rstrip(".")
                + "."
            )
        else:
            claims.append(line.rstrip(".") + ".")

    return claims


def split_evidence_into_sentences(documents, metadatas):
    evidence_items = []

    for index, document in enumerate(documents):
        metadata = metadatas[index]

        page = metadata.get("page", "Unknown")
        source = metadata.get("source", "Unknown")
        document_id = metadata.get("document_id", "Unknown")

        # Preserve the actual heading when it exists.
        heading = None

        if re.search(
            r"customer\s+responsibilities",
            document,
            flags=re.IGNORECASE
        ):
            heading = "Customer Responsibilities"

        # Split on bullet symbols and line breaks first.
        segments = re.split(
            r"[•●▪◦\n]+",
            document
        )

        for segment in segments:
            segment = segment.strip()

            if not segment:
                continue

            # Split each segment into individual sentences.
            sentences = re.split(
                r"(?<=[.!?])\s+",
                segment
            )

            for sentence in sentences:
                sentence = sentence.strip()

                if len(sentence.split()) < 3:
                    continue

                # Do not add an artificial responsibility statement.
                # Preserve only the original evidence and genuine heading.
                if heading:
                    contextual_text = (
                        f"{heading}: {sentence}"
                    )
                else:
                    contextual_text = sentence

                evidence_items.append({
                    "evidence_id": f"E{index + 1}",
                    "page": page,
                    "source": source,
                    "document_id": document_id,
                    "original_text": sentence,
                    "contextual_text": contextual_text,
                })

    return evidence_items


def load_nli_model():
    print("\nLoading NLI model...")

    model = CrossEncoder(NLI_MODEL_NAME)

    print("NLI model loaded.")

    return model


def predict_pairs(model, pairs):
    predictions = model.predict(
        pairs,
        apply_softmax=True,
        show_progress_bar=True
    )

    results = []

    for prediction in predictions:
        results.append({
            "contradiction": float(prediction[0]),
            "entailment": float(prediction[1]),
            "neutral": float(prediction[2]),
        })

    return results


def evaluate_claims(model, claims, evidence_items):
    all_rows = []

    for claim_number, claim in enumerate(claims, start=1):
        print("\n" + "=" * 85)
        print(f"CLAIM {claim_number}: {claim}")
        print("=" * 85)

        original_pairs = [
            (claim, item["original_text"])
            for item in evidence_items
        ]

        contextual_pairs = [
            (claim, item["contextual_text"])
            for item in evidence_items
        ]

        original_predictions = predict_pairs(
            model,
            original_pairs
        )

        contextual_predictions = predict_pairs(
            model,
            contextual_pairs
        )

        claim_rows = []

        for index, item in enumerate(evidence_items):
            original = original_predictions[index]
            contextual = contextual_predictions[index]

            row = {
                "claim_number": claim_number,
                "claim": claim,
                "evidence_id": item["evidence_id"],
                "page": item["page"],
                "source": item["source"],
                "document_id": item["document_id"],
                "original_evidence": item["original_text"],
                "contextual_evidence": item["contextual_text"],
                "original_contradiction": original["contradiction"],
                "original_entailment": original["entailment"],
                "original_neutral": original["neutral"],
                "contextual_contradiction": contextual["contradiction"],
                "contextual_entailment": contextual["entailment"],
                "contextual_neutral": contextual["neutral"],
            }

            claim_rows.append(row)
            all_rows.append(row)

        # Display the five strongest original-evidence matches.
        top_original = sorted(
            claim_rows,
            key=lambda row: row["original_entailment"],
            reverse=True
        )[:5]

        print("\nTOP 5 ORIGINAL EVIDENCE MATCHES")

        for row in top_original:
            print(
                f"\n{row['evidence_id']} | Page {row['page']} "
                f"| Entailment: {row['original_entailment']:.4f} "
                f"| Contradiction: {row['original_contradiction']:.4f}"
            )
            print(row["original_evidence"])

        # Display the five strongest contextual-evidence matches.
        top_contextual = sorted(
            claim_rows,
            key=lambda row: row["contextual_entailment"],
            reverse=True
        )[:5]

        print("\nTOP 5 CONTEXT-PRESERVED MATCHES")

        for row in top_contextual:
            print(
                f"\n{row['evidence_id']} | Page {row['page']} "
                f"| Entailment: {row['contextual_entailment']:.4f} "
                f"| Contradiction: {row['contextual_contradiction']:.4f}"
            )
            print(row["contextual_evidence"])

    return all_rows


def save_results(rows):
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not rows:
        print("No results to save.")
        return

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCSV saved: {OUTPUT_FILE}")


def main():
    print("\nNLI PAIR-QUALITY COMPARISON EXPERIMENT")
    print("=" * 85)

    print("\nRetrieving document evidence...")

    answer, documents, metadatas = generate_uncited_answer()

    print("\nGENERATED ANSWER")
    print("=" * 85)
    print(answer)

    claims = extract_claims(answer)

    print(f"\nExtracted claims: {len(claims)}")

    for index, claim in enumerate(claims, start=1):
        print(f"{index}. {claim}")

    print("\nSegmenting evidence...")

    evidence_items = split_evidence_into_sentences(
        documents,
        metadatas
    )

    print(f"Evidence sentences: {len(evidence_items)}")

    model = load_nli_model()

    print("\nComparing original and context-preserved evidence...")

    rows = evaluate_claims(
        model,
        claims,
        evidence_items
    )

    save_results(rows)

    print("\n" + "=" * 85)
    print("EXPERIMENT SUMMARY")
    print("=" * 85)
    print(f"Claims: {len(claims)}")
    print(f"Evidence sentences: {len(evidence_items)}")
    print(f"Original comparisons: {len(rows)}")
    print(f"Contextual comparisons: {len(rows)}")
    print(f"Total NLI predictions: {len(rows) * 2}")

    print("\nThis experiment compares NLI scores.")
    print("It does not establish factual accuracy or verified citations.")


if __name__ == "__main__":
    main()