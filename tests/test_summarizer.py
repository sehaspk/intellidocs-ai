
from rag.summarizer import summarize_document


def main():

    print("=" * 55)
    print("INTELLIDOCS AI - DOCUMENT SUMMARIZATION TEST")
    print("=" * 55)

    # Test the Case Study document
    document_id = "case_study_diya"

    print("\nGenerating document summary...")
    print("Document ID:", document_id)

    result = summarize_document(document_id)

    print("\n" + "=" * 55)
    print("DOCUMENT SUMMARY")
    print("=" * 55)

    print("\nOverview:")
    print(result["summary"])

    print("\nKey Points:")

    for point in result["key_points"]:
        print("-", point)

    print("\nImportant Topics:")

    for topic in result["important_topics"]:
        print("-", topic)

    print("\nConclusion:")
    print(result["conclusion"])

    print("\nTotal Chunks Processed:")
    print(result["total_chunks"])

    assert result["summary"]
    assert result["key_points"]
    assert result["important_topics"]
    assert result["conclusion"]

    print("\nSUCCESS: Document summarization test passed!")


if __name__ == "__main__":
    main()
