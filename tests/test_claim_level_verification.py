
import csv
import re
from pathlib import Path

from rag.retriever import search_documents


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

# Each claim has manually defined subject and action synonyms.
# These are diagnostic rules, not learned semantic classifications.

CLAIMS = [
    {
        "claim": "AWS customers are responsible for protecting account credentials and identities.",
        "subject": ["account", "credentials", "identities", "identity"],
        "action": ["protect", "protecting", "protected"],
    },
    {
        "claim": "AWS customers are responsible for configuring IAM permissions correctly.",
        "subject": ["iam", "permissions", "permission"],
        "action": ["configure", "configuring", "configured", "configurations"],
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


CUSTOMER_HEADING = re.compile(
    r"\bcustomer\s+responsibilit(?:y|ies)\b",
    re.IGNORECASE,
)

AWS_HEADING = re.compile(
    r"\bAWS\s+responsibilit(?:y|ies)\b",
    re.IGNORECASE,
)

SHARED_HEADING = re.compile(
    r"\bshared responsibility model\b",
    re.IGNORECASE,
)

CUSTOMER_RESPONSIBILITY = re.compile(
    r"\bcustomers?\b.{0,120}\b"
    r"(?:are responsible|remain responsible|must|should|need to|have to)\b",
    re.IGNORECASE,
)

CUSTOMER_ACTION = re.compile(
    r"\bcustomers?\b.{0,120}\b"
    r"(?:configure|protect|secure|manage|maintain|monitor|"
    r"enable|respond|review|control)\w*\b",
    re.IGNORECASE,
)


def tokenize(text):
    return set(
        re.findall(
            r"\b[a-zA-Z0-9_]+\b",
            (text or "").lower(),
        )
    )


def clean_text(text):
    text = re.sub(r"\s+", " ", text or "")
    return text.strip(" \t-•●▪*")


def extract_evidence_units(passage, metadata):
    """
    Preserve responsibility headings while extracting
    individual evidence segments.
    """

    raw_segments = re.split(
        r"\n+|[•●▪]",
        (passage or "").replace("\r", "\n"),
    )

    current_heading = ""
    units = []

    for raw_segment in raw_segments:

        segment = clean_text(raw_segment)

        if not segment:
            continue

        if CUSTOMER_HEADING.search(segment):

            current_heading = "Customer Responsibilities"

            segment = CUSTOMER_HEADING.sub("", segment)
            segment = clean_text(segment)

            if not segment:
                continue

        elif AWS_HEADING.search(segment):

            current_heading = "AWS Responsibilities"

            segment = AWS_HEADING.sub("", segment)
            segment = clean_text(segment)

            if not segment:
                continue

        elif SHARED_HEADING.search(segment):

            current_heading = "Shared Responsibility Context"

            segment = SHARED_HEADING.sub("", segment)
            segment = clean_text(segment)

            if not segment:
                continue

        sentences = re.split(
            r"(?<=[.!?])\s+(?=[A-Z])",
            segment,
        )

        for sentence in sentences:

            sentence = clean_text(sentence)

            if len(sentence.split()) < 3:
                continue

            units.append({
                "page": metadata.get("page"),
                "source": metadata.get("source"),
                "document_id": metadata.get("document_id"),
                "heading_context": current_heading,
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


def check_responsibility(evidence, heading_context, include_heading):
    """
    Compare direct sentence attribution with heading-based
    attribution. A heading is only used in the second variant.
    """

    if CUSTOMER_RESPONSIBILITY.search(evidence):
        return True, "EXPLICIT_CUSTOMER_RESPONSIBILITY"

    if CUSTOMER_ACTION.search(evidence):
        return True, "EXPLICIT_CUSTOMER_ACTION"

    if (
        include_heading
        and heading_context == "Customer Responsibilities"
    ):
        return True, "CUSTOMER_HEADING_CONTEXT"

    return False, "NO_CUSTOMER_ATTRIBUTION"


def verify_evidence(claim_item, unit, include_heading):

    evidence = unit["evidence"]
    heading_context = unit["heading_context"]

    subject_found, matched_subjects = check_terms(
        evidence,
        claim_item["subject"],
    )

    action_found, matched_actions = check_terms(
        evidence,
        claim_item["action"],
    )

    responsibility_found, responsibility_type = (
        check_responsibility(
            evidence,
            heading_context,
            include_heading,
        )
    )

    if subject_found and action_found and responsibility_found:
        result = "ALL_THREE_MATCH"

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
        "result": result,
    }


def main():

    print("\nCLAIM-LEVEL EVIDENCE VERIFICATION")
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

            for variant in ["evidence_only", "heading_plus_evidence"]:

                include_heading = (
                    variant == "heading_plus_evidence"
                )

                verification = verify_evidence(
                    claim_item,
                    unit,
                    include_heading,
                )

                if include_heading and unit["heading_context"]:
                    displayed_evidence = (
                        unit["heading_context"]
                        + ": "
                        + unit["evidence"]
                    )
                else:
                    displayed_evidence = unit["evidence"]

                row = {
                    "claim_number": claim_number,
                    "claim": claim,
                    "evidence_number": evidence_number,
                    "variant": variant,
                    "page": unit["page"],
                    "source": unit["source"],
                    "document_id": unit["document_id"],
                    "heading_context": unit["heading_context"],
                    "evidence": displayed_evidence,
                    **verification,
                }

                claim_rows.append(row)
                all_rows.append(row)

        for variant in ["evidence_only", "heading_plus_evidence"]:

            variant_rows = [
                row for row in claim_rows
                if row["variant"] == variant
            ]

            matches = [
                row for row in variant_rows
                if row["result"] == "ALL_THREE_MATCH"
            ]

            print("\n" + "-" * 75)
            print("VARIANT:", variant)

            print(
                "Evidence units with all three signals:",
                len(matches),
            )

            print("\nTOP MATCHES:")

            for row in matches[:5]:

                print(
                    f"\nPage {row['page']} | "
                    f"Result: {row['result']}"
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

            if not matches:
                print("No evidence unit passed all three checks.")

    report_directory = Path("reports")
    report_directory.mkdir(exist_ok=True)

    output_file = (
        report_directory / "claim_level_verification.csv"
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
    print("Evidence units:", len(all_rows) // 2)
    print("Total comparisons:", len(all_rows))

    print("CSV saved:", output_file)


if __name__ == "__main__":
    main()
