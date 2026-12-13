
import re
from collections import defaultdict

from rag.vector_store import collection


DOCUMENT_ID = "case_study_diya"

TARGET_PAGES = [8, 9, 13, 19, 21, 28]

# Standalone headings that should not become evidence.
HEADINGS = {
    "aws responsibilities",
    "customer responsibilities",
    "key management",
    "practical example",
    "network security controls",
    "security groups",
    "network acls",
    "encryption at rest",
    "encryption in transit",
    "monitoring and logging",
    "role of governance",
    "security awareness and employee training",
    "findings and recommendations",
    "typical incident response process",
}


def split_into_units(text):

    text = re.sub(r"\r\n?", "\n", str(text))

    # Remove page headers such as:
    # 19 Cloud Security Management in Amazon Web Services (AWS) | Page 19
    text = re.sub(
        r"\b\d+\s+Cloud Security Management in Amazon Web Services "
        r"\(AWS\)\s*\|\s*Page\s*\d+",
        "",
        text,
        flags=re.IGNORECASE
    )

    units = []

    for line in text.split("\n"):

        line = line.strip()

        if not line:
            continue

        # Separate common bullet markers.
        line = re.sub(r"\s*[•●▪]\s*", "\n", line)

        for part in line.split("\n"):

            part = re.sub(r"^[\-*]\s*", "", part.strip())

            if not part:
                continue

            # Remove standalone numbered list markers.
            if re.fullmatch(r"\d+[.)]", part):
                continue

            # Remove standalone headings.
            if part.casefold() in HEADINGS:
                continue

            # Remove numbered section headings when they have no
            # accompanying explanatory content.
            if re.fullmatch(r"\d+(?:\.\d+)*\s+[A-Z][A-Za-z /&-]+", part):
                continue

            # Keep numbered incident-response steps intact.
            if re.match(r"^\d+[.)]\s+", part):
                units.append(part)
                continue

            sentences = re.split(
                r"(?<=[.!?])\s+(?=[A-Z0-9])",
                part
            )

            for sentence in sentences:

                sentence = sentence.strip()

                if len(sentence) < 20:
                    continue

                if sentence.casefold() in HEADINGS:
                    continue

                units.append(sentence)

    # Remove duplicate units while preserving order.
    unique_units = []
    seen = set()

    for unit in units:

        normalized = re.sub(
            r"\s+",
            " ",
            unit
        ).casefold()

        if normalized not in seen:
            seen.add(normalized)
            unique_units.append(unit)

    return unique_units


def normalize_page(value):

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def inspect_evidence():

    print("=" * 90)
    print("INTELLIDOCS AI - IMPROVED EVIDENCE UNIT INSPECTION")
    print("=" * 90)

    results = collection.get(
        where={"document_id": DOCUMENT_ID},
        include=["documents", "metadatas"]
    )

    documents = results.get("documents") or []
    metadatas = results.get("metadatas") or []

    if not documents:
        print("No document chunks found.")
        return

    pages = defaultdict(list)

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        ) or {}

        page = normalize_page(metadata.get("page"))

        if page in TARGET_PAGES:
            pages[page].append({
                "text": document,
                "source": metadata.get("source", "Unknown")
            })

    for page in TARGET_PAGES:

        print("\n" + "=" * 90)
        print("PAGE:", page)
        print("=" * 90)

        page_chunks = pages.get(page, [])

        if not page_chunks:
            print("No chunks found.")
            continue

        unit_number = 0

        for chunk_index, chunk in enumerate(page_chunks, start=1):

            print("\nCHUNK:", chunk_index)
            print("Source:", chunk["source"])
            print("-" * 90)

            units = split_into_units(chunk["text"])

            for unit in units:

                unit_number += 1

                print(f"UNIT {unit_number}: {unit}")

        print("\nTotal evidence units:", unit_number)

    print("\n" + "=" * 90)
    print("INSPECTION COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    inspect_evidence()
