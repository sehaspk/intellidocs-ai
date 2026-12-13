
import json
import re

import ollama

from rag.retriever import search_documents


MODEL_NAME = "qwen2.5:1.5b"
DOCUMENT_ID = "case_study_diya"
TOP_K = 5
MAX_SELECTED = 10


TEST_QUESTIONS = [
    "What are the responsibilities of AWS customers?",
    "How can organizations prevent phishing attacks?",
    "What are the steps in incident response?",
    "How does AWS encryption protect sensitive data?",
    "What network security controls does AWS provide?"
]


def split_into_units(text):
    """
    Split retrieved passages into individual sentences and bullets.

    This is a lightweight experimental parser, not a universal
    document-layout parser.
    """

    text = re.sub(r"\r\n?", "\n", str(text))

    lines = text.split("\n")
    units = []

    for line in lines:

        line = line.strip()

        if not line:
            continue

        # Split common inline bullet markers into separate units.
        line = re.sub(
            r"\s*[•●▪]\s*",
            "\n",
            line
        )

        parts = line.split("\n")

        for part in parts:

            part = part.strip()

            if not part:
                continue

            # Remove common bullet markers.
            part = re.sub(
                r"^[\-*]\s*",
                "",
                part
            ).strip()

            if not part:
                continue

            # Keep numbered list items together.
            if re.match(r"^\d+[.)]\s+", part):
                units.append(part)
                continue

            # Split ordinary prose into sentences.
            sentences = re.split(
                r"(?<=[.!?])\s+(?=[A-Z0-9])",
                part
            )

            for sentence in sentences:

                sentence = sentence.strip()

                if len(sentence) >= 20:
                    units.append(sentence)

    # Remove exact duplicates while preserving order.
    unique_units = []
    seen = set()

    for unit in units:

        normalized = re.sub(
            r"\s+",
            " ",
            unit
        ).casefold()

        if normalized not in seen:
            seen.add(normalized)
            unique_units.append(unit)

    return unique_units


def retrieve_evidence(question):

    results = search_documents(
        question,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]

    evidence = []
    seen_units = set()

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        source = metadata.get("source", "Unknown")
        page = metadata.get("page", 0)

        units = split_into_units(document)

        for unit in units:

            normalized = re.sub(
                r"\s+",
                " ",
                unit
            ).casefold()

            if normalized in seen_units:
                continue

            seen_units.add(normalized)

            evidence_id = f"E{len(evidence) + 1}"

            evidence.append({
                "evidence_id": evidence_id,
                "content": unit,
                "source": source,
                "page": page
            })

    return evidence


def select_evidence(question, evidence):

    if not evidence:
        return []

    evidence_text = "\n\n".join(
        f"[{item['evidence_id']}] {item['content']}"
        for item in evidence
    )

    prompt = f"""
You are an evidence selection system for a document assistant.

Select the evidence IDs that directly answer the user's question.

RULES:

1. Select only IDs from the supplied evidence.
2. Do not create, modify or invent IDs.
3. Select evidence based on its actual meaning, not keyword similarity.
4. Do not select unrelated background information.
5. Do not select evidence about AWS responsibilities when the question
   asks specifically about customer responsibilities.
6. Do not select customer responsibilities when the question asks
   specifically about AWS-provided services.
7. Select all necessary evidence when a question asks for a complete list
   or a sequence of steps.
8. Avoid duplicate or repetitive evidence.
9. If no evidence directly answers the question, return an empty array.
10. Return no more than {MAX_SELECTED} IDs.

Return valid JSON only, using this exact structure:

{{
    "selected_ids": ["E1", "E3"]
}}

AVAILABLE EVIDENCE:

{evidence_text}

QUESTION:

{question}
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        format="json",
        options={
            "temperature": 0
        }
    )

    raw_output = response["message"]["content"].strip()

    print("\nRAW MODEL OUTPUT")
    print("-" * 85)
    print(raw_output)

    try:
        parsed = json.loads(raw_output)

    except json.JSONDecodeError:
        print("FAIL: Invalid JSON.")
        return []

    selected_ids = parsed.get("selected_ids", [])

    if not isinstance(selected_ids, list):
        print("FAIL: selected_ids must be a list.")
        return []

    if len(selected_ids) > MAX_SELECTED:
        print("FAIL: Too many selected IDs.")
        return []

    valid_ids = {
        item["evidence_id"]
        for item in evidence
    }

    verified_ids = []

    for evidence_id in selected_ids:

        if (
            isinstance(evidence_id, str)
            and evidence_id in valid_ids
            and evidence_id not in verified_ids
        ):
            verified_ids.append(evidence_id)

        else:
            print("REJECTED ID:", evidence_id)

    return verified_ids


def run_test(question):

    print("\n" + "=" * 85)
    print("QUESTION:", question)
    print("=" * 85)

    evidence = retrieve_evidence(question)

    print("\nRETRIEVED EVIDENCE UNITS:", len(evidence))

    selected_ids = select_evidence(
        question,
        evidence
    )

    evidence_lookup = {
        item["evidence_id"]: item
        for item in evidence
    }

    print("\nVALIDATED SELECTIONS")
    print("-" * 85)

    for evidence_id in selected_ids:

        item = evidence_lookup[evidence_id]

        print("Evidence ID:", evidence_id)
        print("Source:", item["source"])
        print("Page:", item["page"])
        print("Content:", item["content"])
        print("-" * 85)

    print("Total evidence units:", len(evidence))
    print("Selected IDs:", len(selected_ids))

    if selected_ids:
        print("RESULT: PASS - All selected IDs exist.")
    else:
        print("RESULT: NO EVIDENCE SELECTED.")


def main():

    print("=" * 85)
    print("INTELLIDOCS AI - DETERMINISTIC EVIDENCE SELECTION")
    print("=" * 85)

    for question in TEST_QUESTIONS:

        try:
            run_test(question)

        except Exception as error:
            print("\nTEST ERROR:", error)


if __name__ == "__main__":
    main()
