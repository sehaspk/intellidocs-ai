
import re
import numpy as np
import ollama

from rag.retriever import search_documents
from rag.embedding_generator import generate_embeddings


MODEL_NAME = "qwen2.5:1.5b"
DOCUMENT_ID = "case_study_diya"
TOP_K = 5

QUESTIONS = [
    "What network security controls does AWS provide?",
    "How should organizations manage cryptographic keys?",
    "What are the steps in incident response?",
    "How can organizations prevent phishing attacks?",
    "What are the responsibilities of AWS customers?"
]


def split_sentences(answer):
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    return [s.strip() for s in sentences if s.strip()]


def cosine_similarity_matrix(vectors):
    vectors = np.asarray(vectors, dtype=float)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10

    normalized = vectors / norms
    return normalized @ normalized.T


def generate_uncited_answer(question, documents):
    context = "\n\n".join(
        f"[PASSAGE {i + 1}]\n{doc}"
        for i, doc in enumerate(documents)
    )

    prompt = f"""
You are a document question-answering assistant.

Answer the question using ONLY the supplied document passages.

Rules:
- Use only explicitly supported information.
- Do not use outside knowledge.
- Do not invent details.
- If the passages do not contain enough information, say so.
- Answer the exact question.
- Do not include citations or passage IDs.
- Keep the answer concise.

DOCUMENT PASSAGES:

{context}

QUESTION:

{question}

ANSWER:
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0}
    )

    return response["message"]["content"].strip()


def evaluate_question(question):

    print("\n" + "=" * 90)
    print("QUESTION:", question)
    print("=" * 90)

    results = search_documents(
        question,
        n_results=TOP_K,
        document_id=DOCUMENT_ID
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]

    if not documents:
        print("No evidence retrieved.")
        return

    answer = generate_uncited_answer(question, documents)

    print("\nGENERATED ANSWER")
    print("-" * 90)
    print(answer)

    sentences = split_sentences(answer)

    if not sentences:
        print("\nNo answer sentences to evaluate.")
        return

    # Embed answer sentences and retrieved passages together.
    all_texts = sentences + documents
    embeddings = generate_embeddings(all_texts)

    similarity = cosine_similarity_matrix(embeddings)

    print("\nSENTENCE-TO-EVIDENCE ALIGNMENT")
    print("-" * 90)

    for sentence_index, sentence in enumerate(sentences):

        print(f"\nANSWER SENTENCE {sentence_index + 1}")
        print(sentence)

        passage_start = len(sentences)

        passage_scores = similarity[
            sentence_index,
            passage_start:
        ]

        ranked_indices = np.argsort(
            passage_scores
        )[::-1][:2]

        print("\nClosest evidence passages:")

        for rank, passage_index in enumerate(ranked_indices, 1):

            metadata = (
                metadatas[passage_index]
                if passage_index < len(metadatas)
                else {}
            ) or {}

            score = passage_scores[passage_index]

            print(
                f"\n  Rank: {rank}"
                f"\n  Similarity: {score:.4f}"
                f"\n  Source: {metadata.get('source', 'Unknown')}"
                f"\n  Page: {metadata.get('page', 'Unknown')}"
                f"\n  Passage: {documents[passage_index][:500]}"
            )

    print("\n" + "-" * 90)
    print("NOTE: Similarity indicates textual closeness, not factual support.")


def main():

    for question in QUESTIONS:
        try:
            evaluate_question(question)
        except Exception as error:
            print(f"\nERROR for question: {question}")
            print(error)


if __name__ == "__main__":
    main()
