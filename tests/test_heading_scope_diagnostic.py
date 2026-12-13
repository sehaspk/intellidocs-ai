
import csv
from pathlib import Path

from rag.retriever import search_documents


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

QUERIES = [
    "AWS customers protecting account credentials and identities",
    "AWS customers configuring IAM permissions",
    "AWS customers securing operating systems and applications",
    "AWS customers protecting application data",
    "AWS customers configuring network controls",
    "AWS customers enabling encryption",
    "AWS customers monitoring activity and responding to security events",
]

TARGET_PAGES = {"17", "19", "31"}


def main():

    print("\nHEADING SCOPE DIAGNOSTIC")
    print("=" * 85)

    collected = {}
    total_retrieved = 0

    for query_number, query in enumerate(QUERIES, start=1):

        print("\n" + "=" * 85)
        print(f"QUERY {query_number}: {query}")

        results = search_documents(
            query,
            n_results=TOP_K,
            document_id=DOCUMENT_ID,
        )

        passages = results["documents"][0]
        metadatas = results["metadatas"][0]

        print("Retrieved passages:", len(passages))

        for passage, metadata in zip(passages, metadatas):

            page = str(metadata.get("page", ""))

            if page not in TARGET_PAGES:
                continue

            key = (
                page,
                metadata.get("source"),
                passage,
            )

            if key in collected:
                continue

            collected[key] = {
                "query_number": query_number,
                "query": query,
                "page": page,
                "source": metadata.get("source"),
                "document_id": metadata.get("document_id"),
                "raw_passage": passage,
            }

    print("\n" + "=" * 85)
    print("ORIGINAL RETRIEVED TEXT")
    print("=" * 85)

    for index, item in enumerate(collected.values(), start=1):

        total_retrieved += 1

        print("\n" + "-" * 85)
        print(
            f"PASSAGE {index} | "
            f"PAGE {item['page']} | "
            f"QUERY {item['query_number']}"
        )

        print("Source:", item["source"])
        print("\nRAW TEXT:")

        print(repr(item["raw_passage"]))

        print("\nLINE-BY-LINE VIEW:")

        lines = item["raw_passage"].splitlines()

        if not lines:
            print("[No newline characters in passage]")

        for line_number, line in enumerate(lines, start=1):
            print(f"{line_number:03}: {repr(line)}")

    report_directory = Path("reports")
    report_directory.mkdir(exist_ok=True)

    output_file = (
        report_directory / "heading_scope_diagnostic.csv"
    )

    rows = list(collected.values())

    if rows:

        with output_file.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys()),
            )

            writer.writeheader()
            writer.writerows(rows)

    print("\n" + "=" * 85)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 85)

    print("Unique passages inspected:", total_retrieved)
    print("Target pages:", ", ".join(sorted(TARGET_PAGES)))
    print("CSV saved:", output_file)


if __name__ == "__main__":
    main()
