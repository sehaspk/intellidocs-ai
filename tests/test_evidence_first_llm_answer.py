
import ollama

from tests.test_context_aware_evidence_matching import (
    build_evidence,
    match_question,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "qwen2.5:1.5b"

QUESTIONS = [
    "How does encryption protect sensitive data?",
    "How can organizations prevent phishing attacks?",
    "What are the steps in incident response?",
]

NOT_FOUND_MESSAGE = (
    "The information was not found in the uploaded documents."
)


# ============================================================
# EVIDENCE PREPARATION
# ============================================================

def prepare_evidence(question, evidence_units):

    result = match_question(question, evidence_units)

    if not result["predicted_section"] or not result["evidence"]:
        return []

    prepared = []
    seen = set()

    for unit in result["evidence"]:

        text = " ".join(
            (unit.get("evidence") or "").split()
        ).strip()

        if not text or text.lower() in seen:
            continue

        seen.add(text.lower())

        prepared.append({
            "evidence": text,
            "source": unit.get("source", "Unknown document"),
            "page": unit.get("page", "Unknown"),
            "document_id": unit.get(
                "document_id",
                "Unknown document ID"
            ),
        })

    return prepared


# ============================================================
# LLM ANSWER GENERATION
# ============================================================

def generate_evidence_first_answer(question, evidence_units):

    selected_evidence = prepare_evidence(
        question,
        evidence_units
    )

    if not selected_evidence:
        return {
            "status": "NOT_FOUND",
            "answer": NOT_FOUND_MESSAGE,
            "evidence": [],
        }

    context = "\n\n".join(
        f"Document passage {index + 1}:\n{unit['evidence']}"
        for index, unit in enumerate(selected_evidence)
    )

    prompt = f"""
You are a document question-answering assistant.

Answer the question using ONLY the document passages below.

STRICT RULES:
1. Use only facts explicitly supported by the passages.
2. Do not use outside knowledge.
3. Do not invent facts, examples, recommendations, or steps.
4. Do not add information merely because it is generally true.
5. Keep the answer focused on the question.
6. Use clear and simple language.
7. Do not generate page numbers or citations.
8. If the passages do not answer the question, say:
   "{NOT_FOUND_MESSAGE}"

DOCUMENT PASSAGES:

{context}

QUESTION:
{question}

Write a concise answer based only on the passages.
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        options={
            "temperature": 0,
            "num_predict": 350,
        },
    )

    answer = response["message"]["content"].strip()

    if not answer:
        return {
            "status": "EMPTY_RESPONSE",
            "answer": NOT_FOUND_MESSAGE,
            "evidence": selected_evidence,
        }

    if NOT_FOUND_MESSAGE.lower() in answer.lower():
        return {
            "status": "NOT_FOUND",
            "answer": NOT_FOUND_MESSAGE,
            "evidence": [],
        }

    return {
        "status": "SUCCESS",
        "answer": answer,
        "evidence": selected_evidence,
    }


# ============================================================
# DISPLAY
# ============================================================

def display_result(question, result):

    print("\n" + "=" * 75)
    print(f"QUESTION: {question}")
    print("=" * 75)

    print("\nAI-GENERATED ANSWER:")
    print(result["answer"])

    print("\nSUPPORTING DOCUMENT EVIDENCE:")

    if result["evidence"]:

        for index, unit in enumerate(result["evidence"], start=1):

            print(f"\nEVIDENCE {index}:")
            print(unit["evidence"])
            print(
                f"Source: {unit['source']} | "
                f"Page: {unit['page']} | "
                f"Document ID: {unit['document_id']}"
            )

    else:
        print("No supporting evidence available.")

    print(f"\nSTATUS: {result['status']}")


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 75)
    print("EVIDENCE-FIRST LLM ANSWER EVALUATION")
    print("=" * 75)

    print("\nLoading extracted document evidence...")

    evidence_units = build_evidence()

    print(f"Evidence units loaded: {len(evidence_units)}")
    print(f"LLM model: {MODEL_NAME}")

    successful = 0
    failed = 0

    for question in QUESTIONS:

        try:

            result = generate_evidence_first_answer(
                question,
                evidence_units
            )

            display_result(question, result)

            if result["status"] == "SUCCESS":
                successful += 1
            else:
                failed += 1

        except Exception as error:

            failed += 1

            print("\nERROR:")
            print(str(error))

    total = len(QUESTIONS)

    print("\n" + "=" * 75)
    print("FINAL RESULTS")
    print("=" * 75)

    print(f"Questions tested: {total}")
    print(f"Successful answers: {successful}")
    print(f"Failed answers: {failed}")

    if total:
        print(
            f"Answer generation success rate: "
            f"{successful / total * 100:.2f}%"
        )

    print("\nIMPORTANT:")
    print("Page references come from the selected document evidence.")
    print("Original evidence is displayed for manual verification.")
    print("Citation display does not prove factual entailment.")
    print("This remains an experimental implementation.")

    print("=" * 75)


if __name__ == "__main__":
    main()
