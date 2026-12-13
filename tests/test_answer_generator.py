
from rag.answer_generator import generate_answer


def test_document_specific_answer():
    question = "What are the responsibilities of AWS customers?"

    print("\n===== DOCUMENT-SPECIFIC ANSWER TEST =====")

    result = generate_answer(
        question,
        document_id="case_study_diya"
    )

    print("\nAI Answer:")
    print(result["answer"])

    print("\n===== SOURCE CITATIONS =====")

    for source in result["sources"]:
        print(
            f"Source: {source['source']} | "
            f"Page: {source['page']} | "
            f"Document ID: {source['document_id']}"
        )

    assert result["sources"], "No citations returned!"

    assert all(
        source["document_id"] == "case_study_diya"
        for source in result["sources"]
    ), "Answer contains citations from another document!"

    print("\nSUCCESS: Document-specific answer verified!")


def test_global_answer():
    question = "What are the responsibilities of AWS customers?"

    print("\n===== GLOBAL ANSWER TEST =====")

    result = generate_answer(question)

    print("\nAI Answer:")
    print(result["answer"])

    assert result["sources"], "No citations returned!"

    print("\nSources retrieved:")

    for source in result["sources"]:
        print(
            f"{source['source']} | "
            f"Page {source['page']} | "
            f"{source['document_id']}"
        )

    print("\nSUCCESS: Global answer generation verified!")


if __name__ == "__main__":
    test_document_specific_answer()
    test_global_answer()
