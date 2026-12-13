
import csv
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.retriever import search_documents


DOCUMENT_ID = "case_study_diya"
TOP_K = 5
MODEL_NAME = "all-MiniLM-L6-v2"

CLAIMS = [
    {
        "claim": "AWS customers are responsible for protecting account credentials and identities.",
        "key_terms": ["account", "credentials", "identities"],
    },
    {
        "claim": "AWS customers are responsible for configuring IAM permissions correctly.",
        "key_terms": ["configure", "iam", "permissions"],
    },
    {
        "claim": "AWS customers are responsible for securing operating systems and applications where applicable.",
        "key_terms": ["operating", "systems", "applications"],
    },
    {
        "claim": "AWS customers are responsible for protecting application data.",
        "key_terms": ["application", "data"],
    },
    {
        "claim": "AWS customers are responsible for configuring network controls.",
        "key_terms": ["network", "controls"],
    },
    {
        "claim": "AWS customers are responsible for enabling suitable encryption.",
        "key_terms": ["encryption"],
    },
    {
        "claim": "AWS customers are responsible for monitoring activity and responding to security events.",
        "key_terms": ["monitoring", "activity", "responding", "security", "events"],
    },
]


def tokenize(text):
    return set(
        re.findall(r"\b[a-zA-Z0-9_]+\b", (text or "").lower())
    )


def split_sentences(text):
    text = (text or "").replace("\r", "\n")

    parts = re.split(r"(?<=[.!?])\s+|\n+", text)

    sentences = []

    for part in parts:
        sentence = re.sub(r"\s+", " ", part).strip()
        sentence = sentence.lstrip("-•* ").strip()

        if len(sentence.split()) < 4:
            continue

        if len(sentence) < 20:
            continue

        sentences.append(sentence)

    return sentences


def calculate_lexical_coverage(key_terms, evidence):
    evidence_tokens = tokenize(evidence)

    matched_terms = [
        term for term in key_terms
        if term.lower() in evidence_tokens
    ]

    coverage = (
        len(matched_terms) / len(key_terms)
        if key_terms else 0.0
    )

    return coverage, matched_terms


def main():

    print("\nCLAIM-SPECIFIC EVIDENCE MATCHING EXPERIMENT")
    print("=" * 85)

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded.")

    all_rows = []

    for claim_number, claim_item in enumerate(CLAIMS, start=1):

        claim = claim_item["claim"]
        key_terms = claim_item["key_terms"]

        print("\n" + "=" * 85)
        print(f"CLAIM {claim_number}: {claim}")

        print("\nRetrieving evidence specifically for this claim...")

        results = search_documents(
            claim,
            n_results=TOP_K,
            document_id=DOCUMENT_ID,
        )

        passages = results["documents"][0]
        metadatas = results["metadatas"][0]

        evidence_items = []

        for passage_index, passage in enumerate(passages):

            metadata = metadatas[passage_index]

            for sentence_index, sentence in enumerate(
                split_sentences(passage)
            ):

                evidence_items.append({
                    "evidence_id": (
                        f"C{claim_number}_P{passage_index + 1}"
                        f"_S{sentence_index + 1}"
                    ),
                    "page": metadata.get("page"),
                    "source": metadata.get("source"),
                    "document_id": metadata.get("document_id"),
                    "evidence": sentence,
                })

        print("Retrieved passages:", len(passages))
        print("Evidence sentences:", len(evidence_items))

        if not evidence_items:
            print("No evidence sentences extracted.")
            continue

        evidence_texts = [
            item["evidence"] for item in evidence_items
        ]

        claim_embedding = model.encode(
            [claim],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        evidence_embeddings = model.encode(
            evidence_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        similarities = np.matmul(
            claim_embedding,
            evidence_embeddings.T,
        )[0]

        claim_rows = []

        for evidence_index, evidence_item in enumerate(evidence_items):

            coverage, matched_terms = calculate_lexical_coverage(
                key_terms,
                evidence_item["evidence"],
            )

            claim_rows.append({
                "claim_number": claim_number,
                "claim": claim,
                "key_terms": ", ".join(key_terms),
                "evidence_id": evidence_item["evidence_id"],
                "page": evidence_item["page"],
                "source": evidence_item["source"],
                "document_id": evidence_item["document_id"],
                "evidence": evidence_item["evidence"],
                "matched_terms": ", ".join(matched_terms),
                "lexical_coverage": coverage,
                "semantic_similarity": float(
                    similarities[evidence_index]
                ),
            })

        lexical_ranked = sorted(
            claim_rows,
            key=lambda row: (
                row["lexical_coverage"],
                row["semantic_similarity"],
            ),
            reverse=True,
        )

        semantic_ranked = sorted(
            claim_rows,
            key=lambda row: row["semantic_similarity"],
            reverse=True,
        )

        print("\nTOP 3 BY LEXICAL COVERAGE")

        for row in lexical_ranked[:3]:

            print(
                f"Page {row['page']} | "
                f"Coverage: {row['lexical_coverage']:.2f} | "
                f"Semantic: {row['semantic_similarity']:.4f}"
            )

            print("Evidence:", row["evidence"])

        print("\nTOP 3 BY SEMANTIC SIMILARITY")

        for row in semantic_ranked[:3]:

            print(
                f"Page {row['page']} | "
                f"Semantic: {row['semantic_similarity']:.4f} | "
                f"Coverage: {row['lexical_coverage']:.2f}"
            )

            print("Evidence:", row["evidence"])

        all_rows.extend(claim_rows)

    if not all_rows:
        raise ValueError("No claim-evidence comparisons were produced.")

    report_directory = Path("reports")
    report_directory.mkdir(exist_ok=True)

    output_file = (
        report_directory / "claim_specific_evidence_matching.csv"
    )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(all_rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 85)
    print("EXPERIMENT SUMMARY")
    print("=" * 85)

    print("Claims:", len(CLAIMS))
    print("Total comparisons:", len(all_rows))
    print("CSV saved:", output_file)


if __name__ == "__main__":
    main()
