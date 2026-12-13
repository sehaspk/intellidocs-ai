
import re
from collections import Counter, defaultdict

from rag.vector_store import collection


DOCUMENT_ID = "case_study_diya"
TARGET_PAGES = [8, 9, 13, 19, 21, 28]


# --------------------------------------------------
# 1. SECTION HEADING PATTERNS
# --------------------------------------------------

HEADING_PATTERNS = [
    (r"(?:\d+(?:\.\d+)*\.?\s+)?AWS Responsibilities",
     "AWS_RESPONSIBILITIES", "AWS Responsibilities"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Customer Responsibilities",
     "CUSTOMER_RESPONSIBILITIES", "Customer Responsibilities"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?AWS Shared Responsibility Model",
     "SHARED_RESPONSIBILITY", "AWS Shared Responsibility Model"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Shared Responsibility Model",
     "SHARED_RESPONSIBILITY", "Shared Responsibility Model"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Incident Response Procedures",
     "INCIDENT_RESPONSE", "Incident Response Procedures"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Typical Incident Response Process",
     "INCIDENT_RESPONSE", "Typical Incident Response Process"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Security Awareness and Employee Training",
     "SECURITY_AWARENESS", "Security Awareness and Employee Training"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Role of Governance",
     "GOVERNANCE", "Role of Governance"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Findings and Recommendations",
     "FINDINGS", "Findings and Recommendations"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Key Findings",
     "FINDINGS", "Key Findings"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Encryption at Rest",
     "ENCRYPTION_AT_REST", "Encryption at Rest"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Encryption in Transit",
     "ENCRYPTION_IN_TRANSIT", "Encryption in Transit"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Data Encryption",
     "ENCRYPTION_GENERAL", "Data Encryption"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Key Management",
     "KEY_MANAGEMENT", "Key Management"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Network Security Controls",
     "NETWORK_SECURITY", "Network Security Controls"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Security Groups",
     "SECURITY_GROUPS", "Security Groups"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Network ACLs",
     "NETWORK_ACLS", "Network ACLs"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Monitoring and Logging",
     "MONITORING_LOGGING", "Monitoring and Logging"),

    (r"(?:\d+(?:\.\d+)*\.?\s+)?Solution to the Security Incident",
     "INCIDENT_SOLUTION", "Solution to the Security Incident"),
]


COMPILED_HEADINGS = [
    (
        re.compile(pattern, re.IGNORECASE),
        section_type,
        heading,
    )
    for pattern, section_type, heading in HEADING_PATTERNS
]


# --------------------------------------------------
# 2. CLEAN STORED DOCUMENT TEXT
# --------------------------------------------------

def clean_text(text):

    text = (text or "").replace("\x00", " ")

    text = re.sub(
        r"\b\d+\s+Cloud Security Management in Amazon Web Services "
        r"\(AWS\)\s*\|\s*Page\s*\d+",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------
# 3. FIND HEADINGS
# --------------------------------------------------

def find_headings(text):

    matches = []

    for pattern, section_type, heading in COMPILED_HEADINGS:

        for match in pattern.finditer(text):

            matches.append({
                "start": match.start(),
                "end": match.end(),
                "section_type": section_type,
                "heading": heading,
            })

    matches.sort(
        key=lambda item: (item["start"], -item["end"])
    )

    filtered = []
    last_end = -1

    for match in matches:

        if match["start"] < last_end:
            continue

        filtered.append(match)
        last_end = match["end"]

    return filtered


# --------------------------------------------------
# 4. RESTORE HEADING CONTEXT
# --------------------------------------------------

def restore_heading_context(sentence, section_type):

    sentence = sentence.strip()

    if section_type == "ENCRYPTION_AT_REST":

        if re.match(r"^(protects|protect|is used|helps)\b",
                    sentence, re.IGNORECASE):

            return "Encryption at rest " + sentence

    if section_type == "ENCRYPTION_IN_TRANSIT":

        if re.match(r"^(protects|protect|is used|helps)\b",
                    sentence, re.IGNORECASE):

            return "Encryption in transit " + sentence

    return sentence


# --------------------------------------------------
# 5. CHECK SENTENCE COMPLETENESS
# --------------------------------------------------

def is_complete_sentence(sentence):

    sentence = sentence.strip()

    if len(sentence) < 12:
        return False

    # A complete sentence should end with punctuation.
    if not re.search(r"[.!?][\"')\]]?$", sentence):
        return False

    # Reject obvious unfinished endings.
    unfinished_endings = {
        "and", "or", "with", "using", "including",
        "such as", "for", "to", "of", "in", "on",
        "at", "by", "from", "the", "a", "an",
        "aws", "that", "which", "because"
    }

    last_word = re.sub(
        r"[.!?\"')\]]+$",
        "",
        sentence.lower()
    ).split()

    if not last_word:
        return False

    if last_word[-1] in unfinished_endings:
        return False

    return True


# --------------------------------------------------
# 6. SPLIT SECTION INTO EVIDENCE UNITS
# --------------------------------------------------

def split_evidence_text(text, section_type="GENERAL"):

    text = text.strip()

    if not text:
        return []

    # Handle common PDF bullet markers.
    parts = re.split(r"[•●▪]", text)

    evidence_units = []

    for part in parts:

        part = part.strip()

        if not part:
            continue

        numbered_parts = re.split(
            r"(?=\b\d+\.\s+[A-Z])",
            part,
        )

        for numbered_part in numbered_parts:

            numbered_part = numbered_part.strip()

            if not numbered_part:
                continue

            numbered_part = re.sub(
                r"^\d+\.\s*",
                "",
                numbered_part,
            )

            if re.fullmatch(r"\d+[\.)]?", numbered_part):
                continue

            sentences = re.split(
                r"(?<=[.!?])\s+(?=[A-Z0-9])",
                numbered_part,
            )

            for sentence in sentences:

                sentence = sentence.strip()

                sentence = restore_heading_context(
                    sentence,
                    section_type
                )

                if not is_complete_sentence(sentence):
                    continue

                evidence_units.append(sentence)

    return evidence_units


# --------------------------------------------------
# 7. CONTEXT-AWARE EXTRACTION
# --------------------------------------------------

def extract_context_aware_units(
    text,
    page,
    source,
    document_id,
):

    text = clean_text(text)
    headings = find_headings(text)

    units = []

    current_position = 0
    current_section = "GENERAL"
    current_heading = "General Content"

    boundaries = headings + [{
        "start": len(text),
        "end": len(text),
        "section_type": None,
        "heading": None,
    }]

    for heading_info in boundaries:

        section_text = text[
            current_position:heading_info["start"]
        ].strip()

        for evidence in split_evidence_text(
            section_text,
            current_section
        ):

            units.append({
                "page": page,
                "source": source,
                "document_id": document_id,
                "heading": current_heading,
                "section_type": current_section,
                "evidence_type": "TEXT_UNIT",
                "evidence": evidence,
            })

        if heading_info["section_type"] is not None:

            current_section = heading_info["section_type"]
            current_heading = heading_info["heading"]

        current_position = heading_info["end"]

    return units


# --------------------------------------------------
# 8. LOAD TARGET PAGES
# --------------------------------------------------

def load_target_pages():

    result = collection.get(
        where={"document_id": DOCUMENT_ID},
        include=["documents", "metadatas"],
    )

    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []

    page_records = []

    for document, metadata in zip(documents, metadatas):

        metadata = metadata or {}

        try:
            page = int(metadata.get("page", 0))
        except (TypeError, ValueError):
            continue

        if page not in TARGET_PAGES:
            continue

        page_records.append({
            "text": document or "",
            "page": page,
            "source": metadata.get(
                "source",
                "Unknown document",
            ),
            "document_id": metadata.get(
                "document_id",
                DOCUMENT_ID,
            ),
        })

    page_records.sort(key=lambda item: item["page"])

    return page_records


# --------------------------------------------------
# 9. MAIN VALIDATION
# --------------------------------------------------

def main():

    print("=" * 75)
    print("CORRECTED CONTEXT-AWARE EVIDENCE EXTRACTION")
    print("=" * 75)

    records = load_target_pages()

    if not records:
        print("ERROR: No target pages found.")
        return

    all_units = []
    page_groups = defaultdict(list)

    for record in records:

        units = extract_context_aware_units(
            record["text"],
            record["page"],
            record["source"],
            record["document_id"],
        )

        page_groups[record["page"]].extend(units)
        all_units.extend(units)

    for index, unit in enumerate(all_units, start=1):
        unit["evidence_id"] = f"E{index}"

    print(f"\nPages inspected: {len(records)}")
    print(f"Total evidence units: {len(all_units)}")

    print("\nSECTION SUMMARY")

    counts = Counter(
        unit["section_type"]
        for unit in all_units
    )

    for section, count in sorted(counts.items()):
        print(f"{section:<30} {count}")

    # Encryption evidence diagnostic.
    print("\n" + "=" * 75)
    print("ENCRYPTION EVIDENCE")
    print("=" * 75)

    encryption_units = [
        unit for unit in all_units
        if unit["section_type"] in {
            "ENCRYPTION_GENERAL",
            "ENCRYPTION_AT_REST",
            "ENCRYPTION_IN_TRANSIT",
        }
    ]

    for unit in encryption_units:

        print(
            f"\nPage {unit['page']} | "
            f"{unit['heading']} | "
            f"{unit['section_type']}"
        )

        print(unit["evidence"])

    # Validate responsibilities.
    page19 = page_groups.get(19, [])

    aws_units = [
        unit for unit in page19
        if unit["section_type"] == "AWS_RESPONSIBILITIES"
    ]

    customer_units = [
        unit for unit in page19
        if unit["section_type"] == "CUSTOMER_RESPONSIBILITIES"
    ]

    print("\n" + "=" * 75)
    print("VALIDATION")
    print("=" * 75)

    checks = {
        "AWS responsibilities: 4 units": len(aws_units) == 4,
        "Customer responsibilities: 7 units": len(customer_units) == 7,
        "Encryption evidence exists": len(encryption_units) >= 4,
        "No incomplete AWS fragment": not any(
            unit["evidence"].strip().lower().endswith("aws")
            for unit in encryption_units
        ),
        "All evidence has valid page metadata": all(
            unit["page"] > 0 for unit in all_units
        ),
        "All evidence has source metadata": all(
            unit["source"] != "Unknown document"
            for unit in all_units
        ),
    }

    for description, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'}: {description}"
        )

    print("\n" + "=" * 75)

    print(
        f"RESULT: {sum(checks.values())}/{len(checks)} "
        "validation checks passed."
    )

    print("=" * 75)


if __name__ == "__main__":
    main()
