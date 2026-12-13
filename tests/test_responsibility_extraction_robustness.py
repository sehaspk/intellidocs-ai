
from rag.retriever import search_documents
from tests.test_structured_evidence_extraction import (
    extract_structured_units
)


DOCUMENT_ID = "case_study_diya"
EXPECTED_CLAIMS = 7

QUERIES = [
    "What are the responsibilities of AWS customers?",
    "What duties do AWS customers have?",
    "What security tasks must AWS customers perform?",
    "What must customers do to secure their AWS environment?",
    "Explain customer responsibilities in the AWS Shared Responsibility Model.",
    "Who is responsible for protecting data and permissions in AWS?",
    "What security configurations are customers responsible for in AWS?"
]


def extract_customer_responsibilities(documents, metadatas):

    claims = []
    seen = set()

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        units = extract_structured_units(
            text=document,
            page=metadata.get("page", 0),
            source=metadata.get("source", "Unknown document"),
            document_id=metadata.get("document_id", DOCUMENT_ID)
        )

        for unit in units:

            if unit.get("section_type") != (
                "CUSTOMER RESPONSIBILITIES"
            ):
                continue

            evidence = unit.get("evidence", "").strip()
            normalized = " ".join(evidence.lower().split())

            if evidence and normalized not in seen:

                seen.add(normalized)

                claims.append({
                    "claim": evidence,
                    "page": unit.get("page"),
                    "source": unit.get("source")
                })

    return claims


def main():

    print("=" * 85)
    print("RESPONSIBILITY EXTRACTION ROBUSTNESS TEST")
    print("=" * 85)

    passed = 0

    for number, query in enumerate(QUERIES, start=1):

        print(f"\nTEST {number}: {query}")

        results = search_documents(
            query,
            n_results=5,
            document_id=DOCUMENT_ID
        )

        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]

        documents = documents[0] if documents else []
        metadatas = metadatas[0] if metadatas else []

        retrieved_pages = [
            metadata.get("page")
            for metadata in metadatas
        ]

        claims = extract_customer_responsibilities(
            documents,
            metadatas
        )

        page_19_found = any(
            claim["page"] == 19
            for claim in claims
        )

        success = (
            len(claims) == EXPECTED_CLAIMS
            and page_19_found
        )

        if success:
            passed += 1

        print(f"Retrieved pages: {retrieved_pages}")
        print(f"Extracted claims: {len(claims)}")
        print(f"Page 19 evidence found: {page_19_found}")
        print(f"Result: {'PASS' if success else 'FAIL'}")

    print("\n" + "=" * 85)
    print("FINAL RESULTS")
    print("=" * 85)

    print(f"Total tests: {len(QUERIES)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(QUERIES) - passed}")
    print(f"Pass rate: {passed / len(QUERIES) * 100:.2f}%")

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
