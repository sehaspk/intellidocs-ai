
import csv
import re
from pathlib import Path

from rag.retriever import search_documents


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

CLAIMS = [
    {
        "claim": "AWS customers are responsible for protecting account credentials and identities.",
        "subject": ["account", "credentials", "identities", "identity"],
        "action": ["protect", "protecting", "protected"],
    },
    {
        "claim": "AWS customers are responsible for configuring IAM permissions correctly.",
        "subject": ["iam", "permissions", "permission"],
        "action": ["configure", "configuring", "configured"],
    },
    {
        "claim": "AWS customers are responsible for securing operating systems and applications where applicable.",
        "subject": ["operating", "systems", "system", "applications", "application"],
        "action": ["secure", "securing", "secured"],
    },
    {
        "claim": "AWS customers are responsible for protecting application data.",
        "subject": ["application", "applications", "data"],
        "action": ["protect", "protecting", "protected", "secure", "securing"],
    },
    {
        "claim": "AWS customers are responsible for configuring network controls.",
        "subject": ["network", "controls", "control"],
        "action": ["configure", "configuring", "configured"],
    },
    {
        "claim": "AWS customers are responsible for enabling suitable encryption.",
        "subject": ["encryption", "encrypt"],
        "action": ["enable", "enabling", "enabled"],
    },
    {
        "claim": "AWS customers are responsible for monitoring activity and responding to security events.",
        "subject": ["activity", "activities", "security", "events", "event"],
        "action": ["monitor", "monitoring", "respond", "responding", "response"],
    },
]


VARIANTS = [
    "evidence_only",
    "legacy_heading_scope",
    "scoped_heading_scope",
]


CUSTOMER_HEADING = re.compile(
    r"\bcustomer\s+responsibilit(?:y|ies)\b",
    re.IGNORECASE,
)

AWS_HEADING = re.compile(
    r"\bAWS\s+responsibilit(?:y|ies)\b",
    re.IGNORECASE,
)

SHARED_HEADING = re.compile(
    r"\bshared responsibility(?: model)?\b",
    re.IGNORECASE,
)

# Explicit attribution must occur within the evidence sentence.
EXPLICIT_CUSTOMER_RESPONSIBILITY = re.compile(
    r"\bcustomers?\b.{0,100}\b"
    r"(?:are|remain)\s+responsible\b",
    re.IGNORECASE,
)

EXPLICIT_CUSTOMER_ACTION = re.compile(
    r"\bcustomers?\b.{0,100}\b"
    r"(?:must|should|need to|have to)\s+"
    r"(?:configure|protect|secure|manage|maintain|"
    r"monitor|enable|respond|review|control)\w*\b",
    re.IGNORECASE,
)


def clean_text(text):
    text = re.sub(r"\s+", " ", text or "")
    return text.strip(" \t-•●▪*")


def tokenize(text):
    return set(
        re.findall(
            r"\b[a-zA-Z0-9_]+\b",
            (text or "").lower(),
        )
    )


def is_generic_heading(line):
    """
    Conservative heading detector.

    Recognizes short section-title-like lines so that an old
    responsibility heading cannot remain active indefinitely.
    """

    line = clean_text(line)

    if not line or len(line.split()) > 9:
        return False

    if re.search(r"[.!?;]", line):
        return False

    if line.startswith(("•", "-", "*", "▪")):
        return False

    # Numbered headings, such as "5.5 Audit Processes".
    if re.match(r"^\d+(?:\.\d+)*\s+\w+", line):
        return True

    words = line.split()

    # Require at least two words for ordinary title-like headings.
    if len(words) < 2:
        return False

    # Most words should begin with uppercase letters.
    capitalized = sum(
        1 for word in words
        if word[0].isupper()
    )

    return capitalized / len(words) >= 0.7


def split_sentences(text):
    text = clean_text(text)

    if not text:
        return []

    return [
        clean_text(sentence)
        for sentence in re.split(
            r"(?<=[.!?])\s+(?=[A-Z])",
            text,
        )
        if len(sentence.split()) >= 3
    ]


def detect_heading(line):
    if CUSTOMER_HEADING.search(line):
        return "Customer Responsibilities"

    if AWS_HEADING.search(line):
        return "AWS Responsibilities"

    if SHARED_HEADING.search(line):
        return "Shared Responsibility Context"

    return None


def extract_evidence_units(passage, metadata):
    """
    Extract evidence sentences while tracking two heading states:

    legacy_heading:
        Retains the previous behavior of carrying a recognized
        heading forward until another recognized heading appears.

    scoped_heading:
        Resets when a new section-like heading is encountered.
    """

    passage = (passage or "").replace("\r", "\n")

    # Preserve common bullet boundaries even when extraction
    # places several bullets on one line.
    passage = re.sub(
        r"\s+[•●▪]\s+",
        "\n",
        passage,
    )

    lines = passage.split("\n")

    legacy_heading = ""
    scoped_heading = ""

    units = []

    for raw_line in lines:

        line = clean_text(raw_line)

        if not line:
            continue

        heading = detect_heading(line)

        if heading:
            legacy_heading = heading
            scoped_heading = heading

            # Remove the heading itself if text follows it.
            line = CUSTOMER_HEADING.sub("", line)
            line = AWS_HEADING.sub("", line)
            line = SHARED_HEADING.sub("", line)
            line = clean_text(line)

            if not line:
                continue

        elif is_generic_heading(line):
            # Legacy behavior keeps the previous recognized heading.
            # Scoped behavior clears it at a new section.
            scoped_heading = ""
            continue

        for sentence in split_sentences(line):

            units.append({
                "page": metadata.get("page"),
                "source": metadata.get("source"),
                "document_id": metadata.get("document_id"),
                "legacy_heading": legacy_heading,
                "scoped_heading": scoped_heading,
                "evidence": sentence,
            })

    return units


def check_terms(text, terms):
    tokens = tokenize(text)

    matched = [
        term for term in terms
        if term.lower() in tokens
    ]

    return bool(matched), matched


def check_responsibility(evidence, heading, use_heading):

    # First check for explicit customer attribution in this
    # evidence sentence itself.
    if EXPLICIT_CUSTOMER_RESPONSIBILITY.search(evidence):
        return True, "EXPLICIT_CUSTOMER_RESPONSIBILITY"

    if EXPLICIT_CUSTOMER_ACTION.search(evidence):
        return True, "EXPLICIT_CUSTOMER_ACTION"

    # Heading attribution is only used in heading-based variants.
    if (
        use_heading
        and heading == "Customer Responsibilities"
    ):
        return True, "CUSTOMER_HEADING_CONTEXT"

    return False, "NO_CUSTOMER_ATTRIBUTION"


def verify(claim_item, unit, variant):

    evidence = unit["evidence"]

    subject_found, matched_subjects = check_terms(
        evidence,
        claim_item["subject"],
    )

    action_found, matched_actions = check_terms(
        evidence,
        claim_item["action"],
    )

    if variant == "evidence_only":
        heading = ""
        use_heading = False

    elif variant == "legacy_heading_scope":
        heading = unit["legacy_heading"]
        use_heading = True

    else:
        heading = unit["scoped_heading"]
        use_heading = True

    responsibility_found, responsibility_type = (
        check_responsibility(
            evidence,
            heading,
            use_heading,
        )
    )

    all_three = (
        subject_found
        and action_found
        and responsibility_found
    )

    if all_three:
        result = "ALL_THREE_SIGNALS"

    elif subject_found and action_found:
        result = "SUBJECT_AND_ACTION_ONLY"

    elif subject_found and responsibility_found:
        result = "SUBJECT_AND_RESPONSIBILITY_ONLY"

    elif action_found and responsibility_found:
        result = "ACTION_AND_RESPONSIBILITY_ONLY"

    elif subject_found:
        result = "SUBJECT_ONLY"

    elif action_found:
        result = "ACTION_ONLY"

    elif responsibility_found:
        result = "RESPONSIBILITY_ONLY"

    else:
        result = "NO_MATCH"

    return {
        "subject_match": subject_found,
        "matched_subjects": ", ".join(matched_subjects),
        "action_match": action_found,
        "matched_actions": ", ".join(matched_actions),
        "responsibility_match": responsibility_found,
        "responsibility_type": responsibility_type,
        "all_three_signals": all_three,
        "result": result,
        "heading_used": heading,
    }


def main():

    print("\nSCOPED RESPONSIBILITY VERIFICATION")
    print("=" * 85)

    all_rows = []

    for claim_number, claim_item in enumerate(CLAIMS, start=1):

        claim = claim_item["claim"]

        print("\n" + "=" * 85)
        print(f"CLAIM {claim_number}: {claim}")

        results = search_documents(
            claim,
            n_results=TOP_K,
            document_id=DOCUMENT_ID,
        )

        passages = results["documents"][0]
        metadatas = results["metadatas"][0]

        evidence_units = []

        for passage, metadata in zip(passages, metadatas):

            evidence_units.extend(
                extract_evidence_units(
                    passage,
                    metadata,
                )
            )

        print("Retrieved passages:", len(passages))
        print("Evidence units:", len(evidence_units))

        claim_rows = []

        for evidence_number, unit in enumerate(
            evidence_units,
            start=1,
        ):

            for variant in VARIANTS:

                verification = verify(
                    claim_item,
                    unit,
                    variant,
                )

                row = {
                    "claim_number": claim_number,
                    "claim": claim,
                    "evidence_number": evidence_number,
                    "variant": variant,
                    "page": unit["page"],
                    "source": unit["source"],
                    "document_id": unit["document_id"],
                    "legacy_heading": unit["legacy_heading"],
                    "scoped_heading": unit["scoped_heading"],
                    "evidence": unit["evidence"],
                    **verification,
                }

                claim_rows.append(row)
                all_rows.append(row)

        for variant in VARIANTS:

            variant_rows = [
                row for row in claim_rows
                if row["variant"] == variant
            ]

            all_three = [
                row for row in variant_rows
                if row["all_three_signals"]
            ]

            print("\n" + "-" * 75)
            print("VARIANT:", variant)

            print(
                "Evidence units with all three signals:",
                len(all_three),
            )

            for row in all_three[:5]:

                print(
                    f"\nPage {row['page']} | "
                    f"{row['result']}"
                )

                print(
                    "Heading used:",
                    row["heading_used"] or "None",
                )

                print(
                    "Subject:",
                    row["matched_subjects"] or "None",
                )

                print(
                    "Action:",
                    row["matched_actions"] or "None",
                )

                print(
                    "Responsibility:",
                    row["responsibility_type"],
                )

                print("Evidence:", row["evidence"])

            if not all_three:
                print("No evidence unit passed all three checks.")

    report_directory = Path("reports")
    report_directory.mkdir(exist_ok=True)

    output_file = (
        report_directory
        / "scoped_responsibility_verification.csv"
    )

    if all_rows:

        with output_file.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(all_rows[0].keys()),
            )

            writer.writeheader()
            writer.writerows(all_rows)

    print("\n" + "=" * 85)
    print("EXPERIMENT SUMMARY")
    print("=" * 85)

    print("Claims:", len(CLAIMS))
    print("Evidence units:", len(all_rows) // len(VARIANTS))
    print("Total comparisons:", len(all_rows))
    print("Variants:", len(VARIANTS))
    print("CSV saved:", output_file)


if __name__ == "__main__":
    main()
