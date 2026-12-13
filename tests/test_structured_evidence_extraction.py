
import csv
import re
from pathlib import Path

from rag.retriever import search_documents


# ============================================================
# CONFIGURATION
# ============================================================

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

TARGET_PAGES = {17, 19, 31}

REPORT_DIR = Path("reports")
CSV_PATH = REPORT_DIR / "structured_evidence_extraction_v3.csv"


# ============================================================
# HEADING DEFINITIONS
# ============================================================

NUMBERED_HEADINGS = [
    ("5.1", "ISO/IEC 27001"),
    ("5.2", "SOC 2"),
    ("5.3", "GDPR"),
    ("5.4", "HIPAA"),
    ("5.5", "Audit Processes"),
    ("5.6", "AWS Shared Responsibility Model"),
]

RESPONSIBILITY_HEADINGS = {
    "AWS Responsibilities": "AWS RESPONSIBILITIES",
    "Customer Responsibilities": "CUSTOMER RESPONSIBILITIES",
}

HEADING_ALTERNATIVES = [
    re.escape(number) + r"\s*" + re.escape(title)
    for number, title in NUMBERED_HEADINGS
]

HEADING_ALTERNATIVES.extend(
    re.escape(heading)
    for heading in RESPONSIBILITY_HEADINGS
)

HEADING_ALTERNATIVES.append(r"8\s*\.\s*CONCLUSION")

# Important:
# Do NOT match "Shared Responsibility Model" by itself.
# It frequently appears inside ordinary document sentences.
# Only the numbered 5.6 heading establishes that section.

STRUCTURE_PATTERN = re.compile(
    r"(?P<heading>"
    + "|".join(HEADING_ALTERNATIVES)
    + r")"
    r"|(?P<bullet>[•●▪◦])",
    re.IGNORECASE,
)

PAGE_HEADER_PATTERN = re.compile(
    r"^\s*\d+\s+Cloud Security Management in Amazon Web Services "
    r"\(AWS\)\s*\|\s*Page\s+\d+\s*",
    re.IGNORECASE,
)

WHITESPACE_PATTERN = re.compile(r"\s+")


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    if not text:
        return ""

    text = str(text)
    text = text.replace("\u00a0", " ")
    text = text.replace("\uf0b7", "•")
    text = WHITESPACE_PATTERN.sub(" ", text)

    return text.strip()


def remove_page_header(text):
    return PAGE_HEADER_PATTERN.sub("", text).strip()


def normalize_heading(heading):
    cleaned = clean_text(heading)

    for original, section_type in RESPONSIBILITY_HEADINGS.items():
        if cleaned.lower() == original.lower():
            return original, section_type

    for number, title in NUMBERED_HEADINGS:
        expected = f"{number} {title}"

        if cleaned.lower() == expected.lower():
            if number == "5.6":
                return (
                    "Shared Responsibility Model",
                    "SHARED RESPONSIBILITY CONTEXT",
                )

            return title, "GENERAL"

    if re.fullmatch(
        r"8\s*\.\s*CONCLUSION",
        cleaned,
        re.IGNORECASE,
    ):
        return "CONCLUSION", "GENERAL"

    return cleaned, "GENERAL"


# ============================================================
# SENTENCE EXTRACTION
# ============================================================

def split_sentences(text):
    text = clean_text(text)

    if not text:
        return []

    parts = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9])",
        text,
    )

    return [
        part.strip()
        for part in parts
        if part.strip()
    ]


# ============================================================
# STRUCTURED EVIDENCE EXTRACTION
# ============================================================

def extract_structured_units(text, page, source, document_id):

    text = clean_text(text)
    text = remove_page_header(text)

    if not text:
        return []

    units = []

    # These values are reset for EVERY passage.
    current_heading = None
    current_section = "GENERAL"

    buffer = []

    def flush_buffer():
        """
        Flush buffered content.

        Content under AWS/customer responsibility headings
        is treated as an individual responsibility bullet.
        Other content is split into sentences.
        """

        nonlocal buffer

        segment = clean_text(" ".join(buffer))
        buffer = []

        segment = segment.strip(" •●▪◦|")

        if not segment:
            return

        if current_section in {
            "AWS RESPONSIBILITIES",
            "CUSTOMER RESPONSIBILITIES",
        }:
            evidence_type = "BULLET_OR_SECTION_TEXT"
            sentences = [segment]
        else:
            evidence_type = "SENTENCE"
            sentences = split_sentences(segment)

        for sentence in sentences:
            sentence = clean_text(sentence)

            if not sentence:
                continue

            if re.fullmatch(r"\d+", sentence):
                continue

            units.append({
                "page": page,
                "source": source,
                "document_id": document_id,
                "heading": current_heading,
                "section_type": current_section,
                "evidence_type": evidence_type,
                "evidence": sentence,
            })

    position = 0

    for match in STRUCTURE_PATTERN.finditer(text):

        # Text before the next heading or bullet belongs
        # to the current section.
        preceding_text = text[position:match.start()]

        if preceding_text.strip():
            buffer.append(preceding_text.strip())
            flush_buffer()

        if match.group("heading"):

            # A recognized heading starts a new section.
            heading, section_type = normalize_heading(
                match.group("heading")
            )

            current_heading = heading
            current_section = section_type

        elif match.group("bullet"):

            # The bullet marker separates responsibility items.
            # The following text will be collected until the
            # next structural marker or end of passage.
            buffer = []

        position = match.end()

    # Flush remaining text.
    remaining_text = text[position:]

    if remaining_text.strip():
        buffer.append(remaining_text.strip())

    flush_buffer()

    return units


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve_target_passages():

    unique_passages = {}

    for index, query in enumerate(QUERIES, start=1):

        print("\n" + "=" * 85)
        print(f"QUERY {index}: {query}")

        results = search_documents(
            query,
            n_results=TOP_K,
            document_id=DOCUMENT_ID,
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        print(f"Retrieved passages: {len(documents)}")

        for document, metadata in zip(documents, metadatas):

            metadata = metadata or {}

            try:
                page = int(metadata.get("page", -1))
            except (TypeError, ValueError):
                continue

            if page not in TARGET_PAGES:
                continue

            key = (page, clean_text(document))

            if key not in unique_passages:
                unique_passages[key] = {
                    "page": page,
                    "source": metadata.get("source", ""),
                    "document_id": metadata.get(
                        "document_id",
                        DOCUMENT_ID,
                    ),
                    "text": document,
                }

    return list(unique_passages.values())


# ============================================================
# CSV REPORT
# ============================================================

def save_csv(all_units):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "page",
        "source",
        "document_id",
        "heading",
        "section_type",
        "evidence_type",
        "evidence",
    ]

    with CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(all_units)

    print(f"\nCSV saved: {CSV_PATH}")


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("\nSTRUCTURED EVIDENCE EXTRACTION V3")
    print("=" * 85)

    passages = retrieve_target_passages()

    all_units = []

    for passage in passages:

        extracted = extract_structured_units(
            text=passage["text"],
            page=passage["page"],
            source=passage["source"],
            document_id=passage["document_id"],
        )

        all_units.extend(extracted)

    # --------------------------------------------------------
    # DISPLAY EXTRACTED EVIDENCE
    # --------------------------------------------------------

    print("\n" + "=" * 85)
    print("EXTRACTED STRUCTURED EVIDENCE")
    print("=" * 85)

    for page in sorted(TARGET_PAGES):

        page_units = [
            unit for unit in all_units
            if unit["page"] == page
        ]

        print("\n" + "-" * 85)
        print(f"PAGE: {page}")
        print(f"Extracted evidence units: {len(page_units)}")

        for index, unit in enumerate(page_units, start=1):

            print(f"\nEVIDENCE {index}")
            print(f"Heading: {unit['heading']}")
            print(f"Section: {unit['section_type']}")
            print(f"Type: {unit['evidence_type']}")
            print(f"Text: {unit['evidence']}")

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    save_csv(all_units)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 85)
    print("EXPERIMENT SUMMARY")
    print("=" * 85)

    print(f"Unique passages inspected: {len(passages)}")
    print(f"Extracted evidence units: {len(all_units)}")

    for page in sorted(TARGET_PAGES):

        count = sum(
            1 for unit in all_units
            if unit["page"] == page
        )

        print(f"Page {page} units: {count}")

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    customer_bullets = [
        unit for unit in all_units
        if unit["page"] == 19
        and unit["section_type"] == "CUSTOMER RESPONSIBILITIES"
        and unit["evidence_type"] == "BULLET_OR_SECTION_TEXT"
    ]

    aws_bullets = [
        unit for unit in all_units
        if unit["page"] == 19
        and unit["section_type"] == "AWS RESPONSIBILITIES"
        and unit["evidence_type"] == "BULLET_OR_SECTION_TEXT"
    ]

    page31_leaked_heading = [
        unit for unit in all_units
        if unit["page"] == 31
        and unit["heading"] == "Shared Responsibility Model"
    ]

    print("\n" + "=" * 85)
    print("PARSER VALIDATION")
    print("=" * 85)

    print(
        "Customer responsibility bullets on page 19: "
        f"{len(customer_bullets)} (expected: 7)"
    )

    print(
        "AWS responsibility bullets on page 19: "
        f"{len(aws_bullets)} (expected: 4)"
    )

    print(
        "Page 31 units inheriting page 19 heading: "
        f"{len(page31_leaked_heading)} (expected: 0)"
    )

    print("\nCUSTOMER RESPONSIBILITY BULLETS")

    for unit in customer_bullets:
        print(f"- {unit['evidence']}")

    print("\nAWS RESPONSIBILITY BULLETS")

    for unit in aws_bullets:
        print(f"- {unit['evidence']}")

    print("\nPAGE 31 HEADING CHECK")

    for unit in all_units:
        if unit["page"] == 31:
            print(
                f"- {unit['heading']} | "
                f"{unit['section_type']} | "
                f"{unit['evidence']}"
            )

    print("\n" + "=" * 85)
    print("EXPERIMENT COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()
