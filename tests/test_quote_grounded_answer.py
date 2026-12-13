
import json
import re

import ollama

from rag.retriever import search_documents


MODEL_NAME = "qwen2.5:1.5b"
DOCUMENT_ID = "case_study_diya"
TOP_K = 5
MAX_SELECTIONS = 7
MAX_QUOTE_LENGTH = 350


TEST_QUESTIONS = [
    "What are the responsibilities of AWS customers?",
    "How can organizations prevent phishing attacks?",
    "What are the steps in incident response?",
    "How does AWS encryption protect sensitive data?",
    "What network security controls does AWS provide?"
]


def normalize_text(text):
    return re.sub(
        r"\s+",
        " ",
        str(text)
    ).strip().casefold()


def verify_quote(quote, evidence):
    if not isinstance(quote, str) or len(quote.strip()) < 20:
        return False

    return (
        normalize_text(quote)
        in normalize_text(evidence)
    )


def inspect_quote(quote):
    """Report whether a selection is reasonably concise."""
    if not isinstance(quote, str):
        return False

    if len(quote) > MAX_QUOTE_LENGTH:
        return False

    return True


def run_test(question):

    print("\n" + "=" * 85)
    print("QUESTION:", question)
    print("=" * 85)

    results = search_documents(
        question,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]

    if not documents:
        print("FAIL: No evidence retrieved.")
        return

    evidence = {}

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        evidence_id = f"E{index + 1}"

        evidence[evidence_id] = {
            "content": document,
            "source": metadata.get("source", "Unknown"),
            "page": metadata.get("page", 0)
        }

    context_parts = []

    for evidence_id, item in evidence.items():
        context_parts.append(
            f"[{evidence_id}]\n{item['content']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a precise extractive document question-answering system.

Your task is to select only the smallest exact evidence passages
that directly answer the user's question.

STRICT SELECTION RULES:

1. Copy text exactly from the supplied evidence.
2. Never paraphrase or create new information.
3. Each selection must be ONE complete sentence OR ONE individual bullet.
4. Never select an entire paragraph containing unrelated information.
5. Never combine AWS responsibilities with customer responsibilities
   unless the question explicitly asks for both.
6. Do not select headings by themselves.
7. Do not select general background information unless it directly
   answers the question.
8. Select only directly relevant evidence.
9. Do not repeat the same information.
10. Return no more than {MAX_SELECTIONS} selections.
11. Prefer shorter, specific passages over large passages.
12. If no evidence directly answers the question, return an empty array.

IMPORTANT:
A passage can contain relevant keywords but still be irrelevant
to the question. Select evidence based on what it actually explains.

Return valid JSON only:

{{
    "selections": [
        {{
            "evidence_id": "E1",
            "quote": "One exact sentence or bullet copied from the evidence."
        }}
    ]
}}

DOCUMENT EVIDENCE:

{context}

USER QUESTION:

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
        print("\nFAIL: Invalid JSON.")
        return

    selections = parsed.get("selections", [])

    if not isinstance(selections, list):
        print("\nFAIL: Invalid selections structure.")
        return

    if len(selections) > MAX_SELECTIONS:
        print("\nFAIL: Too many selections.")
        return

    verified_count = 0
    concise_count = 0

    print("\nSELECTION VALIDATION")
    print("-" * 85)

    for selection in selections:

        if not isinstance(selection, dict):
            print("FAIL: Invalid selection.")
            continue

        evidence_id = selection.get("evidence_id")
        quote = selection.get("quote")

        if evidence_id not in evidence:
            print("FAIL: Invalid evidence ID:", evidence_id)
            continue

        exact_match = verify_quote(
            quote,
            evidence[evidence_id]["content"]
        )

        concise = inspect_quote(quote)

        if exact_match:
            verified_count += 1
            print("EXACT QUOTE: PASS")
        else:
            print("EXACT QUOTE: FAIL")

        if concise:
            concise_count += 1
            print("CONCISENESS: PASS")
        else:
            print("CONCISENESS: FAIL - Quote exceeds length limit.")

        item = evidence[evidence_id]

        print("Evidence:", evidence_id)
        print("Source:", item["source"])
        print("Page:", item["page"])
        print("Length:", len(quote) if isinstance(quote, str) else 0)
        print("Quote:", quote)
        print("-" * 85)

    print("Total selections:", len(selections))
    print("Verified quotes:", verified_count)
    print("Concise selections:", concise_count)

    if not selections:
        print("RESULT: NO EVIDENCE SELECTED.")

    elif verified_count == len(selections) and concise_count == len(selections):
        print("RESULT: PASS - All selections are exact and concise.")

    else:
        print("RESULT: NEEDS REVIEW - Some selections failed validation.")


def main():

    print("=" * 85)
    print("INTELLIDOCS AI - PRECISE EVIDENCE EXTRACTION V2")
    print("=" * 85)

    for question in TEST_QUESTIONS:

        try:
            run_test(question)

        except Exception as error:
            print("\nTEST ERROR:", error)


if __name__ == "__main__":
    main()
