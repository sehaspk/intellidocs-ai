
import json

from rag.information_extractor import extract_document_information


# ============================================================
# CONFIGURATION
# ============================================================

DOCUMENT_ID = "case_study_diya"

WORKSPACE_ID = "default"


# ============================================================
# RUN EXTRACTION TEST
# ============================================================

def main():

    print("=" * 65)
    print("INTELLIDOCS AI - STRUCTURED INFORMATION EXTRACTION TEST")
    print("=" * 65)

    print(f"Document ID: {DOCUMENT_ID}")
    print(f"Workspace: {WORKSPACE_ID}")

    print("\nStarting extraction...\n")

    result = extract_document_information(
        document_id=DOCUMENT_ID,
        workspace_id=WORKSPACE_ID
    )

    print("\n" + "=" * 65)
    print("EXTRACTION RESULTS")
    print("=" * 65)

    print(f"\nTotal chunks processed: {result['total_chunks']}")

    categories = [
        "entities",
        "risks",
        "recommendations",
        "security_controls"
    ]

    for category in categories:

        items = result[category]

        print("\n" + "-" * 65)
        print(f"{category.upper()}: {len(items)} extracted")
        print("-" * 65)

        for index, item in enumerate(items, start=1):

            print(f"\n{index}. {item['value']}")

            if "type" in item:
                print(f"   Type: {item['type']}")

            print(f"   Page: {item['page']}")
            print(f"   Evidence: {item['evidence']}")

    print("\n" + "=" * 65)
    print("EXTRACTION TEST COMPLETED")
    print("=" * 65)

    # Save results for inspection.
    with open(
        "data/extraction_test_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nResults saved to:")
    print("data/extraction_test_results.json")


if __name__ == "__main__":
    main()
