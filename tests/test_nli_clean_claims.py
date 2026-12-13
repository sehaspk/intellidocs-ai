
import csv
import re
from pathlib import Path

from sentence_transformers import CrossEncoder

from rag.retriever import search_documents


NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

DOCUMENT_ID = "case_study_diya"
QUESTION = "What are the responsibilities of AWS customers?"

OUTPUT_FILE = Path("reports/nli_clean_claims.csv")


VERB_FORMS = {
    "protect": "protecting",
    "configure": "configuring",
    "secure": "securing",
    "enable": "enabling",
    "monitor": "monitoring",
}


def extract_claims_from_answer(answer):
    claims = []

    for line in answer.splitlines():
        line = line.strip()

        line = re.sub(r"^[-*•]\s*", "", line)
        line = re.sub(r"^\d+[.)]\s*", "", line)

        if not line:
            continue

        # Ignore headings and introductory statements.
        if line.endswith(":"):
            continue

        if line.lower().startswith(
            "aws customer responsibilities include"
        ):
            continue

        # Convert responsibility bullets into grammatical claims.
        first_word = line.split()[0].lower()

        if first_word in VERB_FORMS:
            words = line.split()
            words[0] = VERB_FORMS[first_word]
            line = " ".join(words)

            claim = (
                "AWS customers are responsible for "
                + line.rstrip(".")
                + "."
            )

            claims.append(claim)

        elif line.lower().startswith(
            "aws customers are responsible for"
        ):
            claims.append(line.rstrip(".") + ".")

    return claims


def retrieve_evidence():
    results = search_documents(
        QUESTION,
        n_results=5,
        document_id=DOCUMENT_ID
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    evidence_items = []

    for index, document in enumerate(documents):
        metadata = metadatas[index]

        # Split on bullets and line breaks.
        segments = re.split(
            r"[•●▪◦\n]+",
            document
        )

        for segment in segments:
            segment = segment.strip()

            if not segment:
                continue

            # Split longer text into sentences.
            sentences = re.split(
                r"(?<=[.!?])\s+",
                segment
            )

            for sentence in sentences:
                sentence = sentence.strip()

                if len(sentence.split()) < 3:
                    continue

                evidence_items.append({
                    "evidence_id": f"E{index + 1}",
                    "page": metadata.get("page", "Unknown"),
                    "source": metadata.get("source", "Unknown"),
                    "document_id": metadata.get(
                        "document_id",
                        "Unknown"
                    ),
                    "evidence": sentence,
                })

    return evidence_items


def load_model():
    print("\nLoading NLI model...")

    model = CrossEncoder(NLI_MODEL_NAME)

    print("NLI model loaded.")

    return model


def evaluate_claims(model, claims, evidence_items):
    rows = []

    for claim_number, claim in enumerate(claims, start=1):
        print("\n" + "=" * 85)
        print(f"CLAIM {claim_number}: {claim}")
        print("=" * 85)

        pairs = [
            (claim, item["evidence"])
            for item in evidence_items
        ]

        predictions = model.predict(
            pairs,
            apply_softmax=True,
            show_progress_bar=True
        )

        claim_rows = []

        for index, prediction in enumerate(predictions):
            item = evidence_items[index]

            row = {
                "claim_number": claim_number,
                "claim": claim,
                "evidence_id": item["evidence_id"],
                "page": item["page"],
                "source": item["source"],
                "document_id": item["document_id"],
                "evidence": item["evidence"],
                "contradiction": float(prediction[0]),
                "entailment": float(prediction[1]),
                "neutral": float(prediction[2]),
            }

            rows.append(row)
            claim_rows.append(row)

        top_matches = sorted(
            claim_rows,
            key=lambda item: item["entailment"],
            reverse=True
        )[:8]

        print("\nTOP 8 EVIDENCE MATCHES")

        for item in top_matches:
            print(
                f"\n{item['evidence_id']} | Page {item['page']} "
                f"| Entailment: {item['entailment']:.4f} "
                f"| Contradiction: {item['contradiction']:.4f} "
                f"| Neutral: {item['neutral']:.4f}"
            )

            print(item["evidence"])

    return rows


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
    print("\nCLEAN CLAIM NLI EXPERIMENT")
    print("=" * 85)

    print("\nRetrieving document evidence...")

    evidence_items = retrieve_evidence()

    print(f"Evidence sentences: {len(evidence_items)}")

    # Fixed claims based on the seven responsibilities
    # generated in the previous experiment.
    answer = """
    AWS customer responsibilities include:

    - Protect account credentials and identities.
    - Configure IAM permissions correctly.
    - Secure operating systems and applications where applicable.
    - Protect application data.
    - Configure network controls.
    - Enable suitable encryption.
    - Monitor activity and respond to security events.
    """

    claims = extract_claims_from_answer(answer)

    print(f"\nExtracted claims: {len(claims)}")

    for index, claim in enumerate(claims, start=1):
        print(f"{index}. {claim}")

    if len(claims) != 7:
        raise ValueError(
            f"Expected 7 claims, but extracted {len(claims)}."
        )

    model = load_model()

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
    print(f"Total comparisons: {len(rows)}")

    print("\nNo automatic citation decisions are made.")
    print("This is an experimental pair-quality evaluation.")


if __name__ == "__main__":
    main()
