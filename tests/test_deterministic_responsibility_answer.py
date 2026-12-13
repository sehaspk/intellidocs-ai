
from rag.retriever import search_documents
from tests.test_structured_evidence_extraction import (
    extract_structured_units
)


DOCUMENT_ID = "case_study_diya"

QUERY = "What are the responsibilities of AWS customers?"

EXPECTED_CLAIMS = 7


def main():

    print("=" * 85)
    print("DETERMINISTIC RESPONSIBILITY ANSWER EXPERIMENT")
    print("=" * 85)

    print("\nRetrieving document evidence...")

    results = search_documents(
        QUERY,
        n_results=5,
        document_id=DOCUMENT_ID
    )

    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]

    documents = documents[0] if documents else []
    metadatas = metadatas[0] if metadatas else []

    if not documents:
        print("FAIL: No evidence retrieved.")
        return

    print(f"Retrieved passages: {len(documents)}")

    extracted_claims = []
    seen_claims = set()

    print("\nExtracting structured evidence...")

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        page = metadata.get("page", 0)

        source = metadata.get(
            "source",
            "Unknown document"
        )

        document_id = metadata.get(
            "document_id",
            DOCUMENT_ID
        )

        units = extract_structured_units(
            text=document,
            page=page,
            source=source,
            document_id=document_id
        )

        for unit in units:

            if unit.get("section_type") != (
                "CUSTOMER RESPONSIBILITIES"
            ):
                continue

            evidence = unit.get("evidence", "").strip()

            if not evidence:
                continue

            normalized = " ".join(
                evidence.lower().split()
            )

            if normalized in seen_claims:
                continue

            seen_claims.add(normalized)

            extracted_claims.append({
                "claim": evidence,
                "source": unit.get("source", source),
                "page": unit.get("page", page),
                "document_id": unit.get(
                    "document_id",
                    document_id
                )
            })

    print("\n" + "=" * 85)
    print("EXTRACTED RESPONSIBILITIES")
    print("=" * 85)

    for index, item in enumerate(extracted_claims, start=1):

        print(f"\nCLAIM {index}: {item['claim']}")

        print(
            f"Citation: {item['source']} | "
            f"Page: {item['page']}"
        )

    print("\n" + "=" * 85)
    print("VALIDATION")
    print("=" * 85)

    print(f"Expected claims: {EXPECTED_CLAIMS}")
    print(f"Extracted claims: {len(extracted_claims)}")

    if len(extracted_claims) == EXPECTED_CLAIMS:

        print("\nPASS: All seven responsibilities extracted.")

        print("\nGENERATED ANSWER")
        print("-" * 85)

        print(
            "According to the uploaded document, "
            "AWS customers are responsible for:"
        )

        for index, item in enumerate(extracted_claims, start=1):

            print(
                f"{index}. {item['claim']} "
                f"[{item['source']}, Page {item['page']}]"
            )

    else:

        print("\nFAIL: Expected exactly seven responsibilities.")

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
