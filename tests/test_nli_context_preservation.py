
import csv
import re
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

from rag.retriever import search_documents


MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
DOCUMENT_ID = "case_study_diya"
TOP_K = 5
BATCH_SIZE = 32

CLAIMS = [
    "AWS customers are responsible for protecting account credentials and identities.",
    "AWS customers are responsible for configuring IAM permissions correctly.",
    "AWS customers are responsible for securing operating systems and applications where applicable.",
    "AWS customers are responsible for protecting application data.",
    "AWS customers are responsible for configuring network controls.",
    "AWS customers are responsible for enabling suitable encryption.",
    "AWS customers are responsible for monitoring activity and responding to security events.",
]


def split_sentences(text):
    """Split retrieved passage text into usable evidence sentences."""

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


def extract_heading(passage, sentence):
    """
    Find a likely original heading immediately before
    the evidence sentence in the retrieved passage.

    This is a heuristic, not guaranteed heading extraction.
    """

    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in (passage or "").splitlines()
    ]

    sentence_lower = sentence.lower()

    matching_line = None

    for index, line in enumerate(lines):
        if sentence_lower in line.lower():
            matching_line = index
            break

    if matching_line is None:
        return ""

    for index in range(matching_line - 1, -1, -1):
        candidate = lines[index]

        if not candidate:
            continue

        words = candidate.split()

        if len(words) < 2 or len(words) > 12:
            continue

        if len(candidate) > 100:
            continue

        # Avoid selecting ordinary sentence fragments.
        if re.search(r"[.!?]$", candidate):
            continue

        # Avoid selecting page-number-only lines.
        if re.fullmatch(r"\d+", candidate):
            continue

        return candidate

    return ""


def build_evidence_items(results):
    """Convert retrieved passages into sentence-level evidence."""

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    evidence_items = []

    for document_index, passage in enumerate(documents):

        metadata = metadatas[document_index]

        sentences = split_sentences(passage)

        for sentence_index, sentence in enumerate(sentences):

            heading = extract_heading(
                passage,
                sentence
            )

            evidence_items.append({
                "evidence_id": (
                    f"E{document_index + 1}_S{sentence_index + 1}"
                ),
                "page": metadata.get("page"),
                "source": metadata.get("source"),
                "document_id": metadata.get("document_id"),
                "sentence": sentence,
                "heading": heading,
                "passage": passage,
            })

    return evidence_items


def build_context_variants(item):
    """Create three evidence representations."""

    sentence = item["sentence"]
    heading = item["heading"]
    passage = item["passage"]

    heading_context = (
        f"{heading}. {sentence}"
        if heading
        else sentence
    )

    return [
        {
            "context_type": "sentence_only",
            "evidence_text": sentence,
            "heading_found": bool(heading),
        },
        {
            "context_type": "heading_plus_sentence",
            "evidence_text": heading_context,
            "heading_found": bool(heading),
        },
        {
            "context_type": "full_passage",
            "evidence_text": passage,
            "heading_found": bool(heading),
        },
    ]


def load_nli_model():

    print("\nLoading NLI model...")

    model = CrossEncoder(MODEL_NAME)

    label_mapping = {
        int(index): str(label).lower()
        for index, label in model.model.config.id2label.items()
    }

    required_labels = {
        "contradiction",
        "entailment",
        "neutral",
    }

    if not required_labels.issubset(
        set(label_mapping.values())
    ):
        raise ValueError(
            f"Unexpected NLI labels: {label_mapping}"
        )

    print("Model loaded.")
    print("Label mapping:", label_mapping)

    return model, label_mapping


def predict_pairs(model, label_mapping, pairs):

    all_scores = []

    for start in range(0, len(pairs), BATCH_SIZE):

        batch = pairs[start:start + BATCH_SIZE]

        premises = [pair[0] for pair in batch]
        hypotheses = [pair[1] for pair in batch]

        encoded = model.tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )

        encoded = {
            key: value.to(model.device)
            for key, value in encoded.items()
        }

        with torch.no_grad():
            output = model.model(**encoded)

            probabilities = torch.softmax(
                output.logits,
                dim=-1
            )

        for probability_row in probabilities:

            scores = {
                label_mapping[index]: float(
                    probability_row[index]
                )
                for index in range(len(probability_row))
            }

            all_scores.append(scores)

    return all_scores


def main():

    print("\nCONTEXT-PRESERVED NLI EXPERIMENT")
    print("=" * 85)

    print("\nRetrieving document evidence...")

    results = search_documents(
        "What are the responsibilities of AWS customers?",
        n_results=TOP_K,
        document_id=DOCUMENT_ID,
    )

    evidence_items = build_evidence_items(results)

    print("Retrieved passages:", len(results["documents"][0]))
    print("Evidence sentences:", len(evidence_items))
    print("Claims:", len(CLAIMS))

    if not evidence_items:
        raise ValueError(
            "No evidence sentences were extracted."
        )

    model, label_mapping = load_nli_model()

    comparisons = []
    pairs = []

    for claim_number, claim in enumerate(CLAIMS, start=1):

        for item in evidence_items:

            variants = build_context_variants(item)

            for variant in variants:

                comparisons.append({
                    "claim_number": claim_number,
                    "claim": claim,
                    "evidence_id": item["evidence_id"],
                    "page": item["page"],
                    "source": item["source"],
                    "document_id": item["document_id"],
                    "context_type": variant["context_type"],
                    "heading_found": variant["heading_found"],
                    "evidence": variant["evidence_text"],
                })

                # Correct NLI order:
                # Premise = document evidence
                # Hypothesis = generated claim
                pairs.append((
                    variant["evidence_text"],
                    claim
                ))

    print("\nRunning NLI comparisons...")

    predictions = predict_pairs(
        model,
        label_mapping,
        pairs
    )

    for row, scores in zip(comparisons, predictions):

        row["contradiction"] = scores["contradiction"]
        row["entailment"] = scores["entailment"]
        row["neutral"] = scores["neutral"]

        row["predicted_label"] = max(
            scores,
            key=scores.get
        )

    report_directory = Path("reports")
    report_directory.mkdir(exist_ok=True)

    output_file = (
        report_directory / "nli_context_preservation.csv"
    )

    fieldnames = list(comparisons[0].keys())

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(comparisons)

    print("\n" + "=" * 85)
    print("CONTEXT COMPARISON SUMMARY")
    print("=" * 85)

    context_types = [
        "sentence_only",
        "heading_plus_sentence",
        "full_passage",
    ]

    for claim_number, claim in enumerate(CLAIMS, start=1):

        print("\n" + "-" * 85)
        print(f"CLAIM {claim_number}: {claim}")

        claim_rows = [
            row for row in comparisons
            if row["claim_number"] == claim_number
        ]

        for context_type in context_types:

            matching_rows = [
                row for row in claim_rows
                if row["context_type"] == context_type
            ]

            ranked = sorted(
                matching_rows,
                key=lambda row: row["entailment"],
                reverse=True
            )

            print(f"\n{context_type.upper()}")

            for row in ranked[:3]:

                print(
                    f"Page {row['page']} | "
                    f"Entailment: {row['entailment']:.4f} | "
                    f"Contradiction: {row['contradiction']:.4f} | "
                    f"Neutral: {row['neutral']:.4f}"
                )

                print("Evidence:", row["evidence"][:250])

    print("\n" + "=" * 85)
    print("EXPERIMENT SUMMARY")
    print("=" * 85)

    print("Claims:", len(CLAIMS))
    print("Evidence sentences:", len(evidence_items))
    print("Context variants:", len(context_types))
    print("Total comparisons:", len(comparisons))

    heading_count = sum(
        1 for item in evidence_items
        if item["heading"]
    )

    print("Sentences with detected headings:", heading_count)

    print("\nCSV saved:", output_file)


if __name__ == "__main__":
    main()
