
import ollama

from rag.retriever import search_documents


QUESTION = "What are the responsibilities of AWS customers?"
DOCUMENT_ID = "case_study_diya"


def main():

    print("\nCITATION GENERATION DIAGNOSTIC")
    print("=" * 80)

    results = search_documents(
        QUESTION,
        n_results=5,
        document_id=DOCUMENT_ID
    )

    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]

    documents = documents[0] if documents else []
    metadatas = metadatas[0] if metadatas else []

    if not documents:
        print("No evidence retrieved.")
        return

    context_parts = []

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        evidence_id = f"E{index + 1}"

        context_parts.append(
            f"[{evidence_id}] "
            f"Source: {metadata.get('source', 'Unknown')} | "
            f"Page: {metadata.get('page', 'Unknown')}\n"
            f"{document}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
Answer the question using only the supplied evidence.

Every factual statement must end with a citation such as [E1] or [E2].

Use only the evidence IDs provided.
If the evidence does not answer the question, say so.

EVIDENCE:

{context}

QUESTION:

{QUESTION}

ANSWER:
"""

    response = ollama.chat(
        model="qwen2.5:1.5b",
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

    answer = response["message"]["content"].strip()

    print("\nMODEL OUTPUT:")
    print("-" * 80)
    print(answer)

    print("\nDETECTED CITATIONS:")
    print("-" * 80)

    import re

    citations = re.findall(r"\[E\d+\]", answer)

    print(citations if citations else "NO CITATIONS GENERATED")

    print("\nVALID EVIDENCE IDS:")
    print([f"[E{i + 1}]" for i in range(len(documents))])


if __name__ == "__main__":
    main()
