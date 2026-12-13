
import csv
import re
from pathlib import Path

from rag.retriever import search_documents


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

CLAIMS = [
    {
        "claim": "AWS customers are responsible for protecting account credentials and identities.",
        "topic_terms": ["account", "credentials", "identities"],
    },
    {
        "claim": "AWS customers are responsible for configuring IAM permissions correctly.",
        "topic_terms": ["iam", "permissions", "configure"],
    },
    {
        "claim": "AWS customers are responsible for securing operating systems and applications where applicable.",
        "topic_terms": ["operating", "systems", "applications"],
    },
    {
        "claim": "AWS customers are responsible for protecting application data.",
        "topic_terms": ["application", "data"],
    },
    {
        "claim": "AWS customers are responsible for configuring network controls.",
        "topic_terms": ["network", "controls"],
    },
    {
        "claim": "AWS customers are responsible for enabling suitable encryption.",
        "topic_terms": ["encryption"],
    },
    {
        "claim": "AWS customers are responsible for monitoring activity and responding to security events.",
        "topic_terms": ["monitoring", "activity", "respond", "security", "events"],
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

OTHER_HEADING = re.compile(
    r"\b(?:shared responsibility model|"
    r"security responsibilities|"
    r"responsibility model)\b",
    re.IGNORECASE,
)

EXPLICIT_CUSTOMER_CUE = re.compile(
    r"\bcustomers?\b.{0,100}\b"
    r"(?:responsible|must|should|need to|have to|"
    r"configure|protect|secure|manage|maintain|monitor)\b",
    re.IGNORECASE,
)

EXPLICIT_RESPONSIBILITY_CUE = re.compile(
    r"\bcustomers?\s+(?:are|remain)\s+responsible\b",
    re.IGNORECASE,
)


def tokenize(text):
    return set(
        re.findall(
            r"\b[a-zA-Z0-9_]+\b",
            (text or "").lower(),
        )
    )


def clean_segment(text):
    text = re.sub(r"\s+", " ", text or "")
    text = text.strip(" \t-•●▪*")
    return text.strip()


def extract_evidence_units(passage, metadata):
    """
    Extract evidence while preserving responsibility headings.

    A heading is carried forward to subsequent bullet/sentence
    segments until another responsibility heading is encountered.
    """

    raw_segments = re.split(
        r"\n+|[•●▪]",
        (passage or "").replace("\r", "\n"),
    )

    current_heading = ""
    evidence_units = []

    for raw_segment in raw_segments:

        segment = clean_segment(raw_segment)

        if not segment:
            continue

        if CUSTOMER_HEADING.search(segment):
            current_heading = "Customer Responsibilities"

            segment = CUSTOMER_HEADING.sub("", segment)
            segment = clean_segment(segment)

            if not segment:
                continue

        elif AWS_HEADING.search(segment):
            current_heading = "AWS Responsibilities"

            segment = AWS_HEADING.sub("", segment)
            segment = clean_segment(segment)

            if not segment:
                continue

        elif OTHER_HEADING.search(segment):
            current_heading = "Shared Responsibility Context"

            segment = OTHER_HEADING.sub("", segment)
            segment = clean_segment(segment)

            if not segment:
                continue

        sentences = re.split(
            r"(?<=[.!?])\s+(?=[A-Z])",
            segment,
        )

        for sentence in sentences:

            sentence = clean_segment(sentence)

            if len(sentence.split()) < 3:
                continue

            evidence_units.append({
                "page": metadata.get("page"),
                "source": metadata.get("source"),
                "document_id": metadata.get("document_id"),
                "heading_context": current_heading,
                "evidence": sentence,
            })

    return evidence_units


def calculate_topic_coverage(topic_terms, evidence):
    evidence_tokens = tokenize(evidence)

    matched = [
        term for term in topic_terms
        if term.lower() in evidence_tokens
    ]

    coverage = (
        len(matched) / len(topic_terms)
        if topic_terms else 0.0
    )

    return coverage, matched


def detect_customer_attribution(evidence, heading_context):
    """
    Detect explicit customer-responsibility wording or
    a preserved Customer Responsibilities heading.

    This is a rule-based signal, not proof of entailment.
    """

    if heading_context == "Customer Responsibilities":
        return "HEADING_ATTRIBUTION"

    if EXPLICIT_RESPONSIBILITY_CUE.search(evidence):
        return "EXPLICIT_RESPONSIBILITY"

    if EXPLICIT_CUSTOMER_CUE.search(evidence):
        return "CUSTOMER_ACTION_CUE"

    if heading_context == "AWS Responsibilities":
        return "AWS_HEADING_ONLY"

    if heading_context == "Shared Responsibility Context":
        return "SHARED_CONTEXT_ONLY"

    return "NO_ATTRIBUTION_CUE"


def classify_diagnostic(topic_coverage, attribution_signal):
    has_topic = topic_coverage > 0

    has_attribution = attribution_signal in {
        "HEADING_ATTRIBUTION",
        "EXPLICIT_RESPONSIBILITY",
        "CUSTOMER_ACTION_CUE",
    }

    if has_topic and has_attribution:
        return "TOPIC_AND_ATTRIBUTION"

    if has_topic:
        return "TOPIC_ONLY"

    if has_attribution:
        return "ATTRIBUTION_ONLY"

    return "NEITHER"


def main():

    print("\nRESPONSIBILITY ATTRIBUTION EXPERIMENT")
    print("=" * 85)

    all_rows = []

    for claim_number, claim_item in enumerate(CLAIMS, start=1):

        claim = claim_item["claim"]
        topic_terms = claim_item["topic_terms"]

        print("\n" + "=" * 85)
        print(f"CLAIM {claim_number}: {claim}")

        print("\nRetrieving claim-specific evidence...")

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

            topic_coverage, matched_terms = (
                calculate_topic_coverage(
                    topic_terms,
                    unit["evidence"],
                )
            )

            attribution_signal = detect_customer_attribution(
                unit["evidence"],
                unit["heading_context"],
            )

            diagnostic = classify_diagnostic(
                topic_coverage,
                attribution_signal,
            )

            row = {
                "claim_number": claim_number,
                "claim": claim,
                "evidence_number": evidence_number,
                "page": unit["page"],
                "source": unit["source"],
                "document_id": unit["document_id"],
                "heading_context": unit["heading_context"],
                "evidence": unit["evidence"],
                "topic_terms": ", ".join(topic_terms),
                "matched_topic_terms": ", ".join(matched_terms),
                "topic_coverage": topic_coverage,
                "attribution_signal": attribution_signal,
                "diagnostic": diagnostic,
            }

            claim_rows.append(row)
            all_rows.append(row)

        # Rank by topic relevance first, then attribution signal.
        claim_rows.sort(
            key=lambda row: (
                row["topic_coverage"],
                row["attribution_signal"] in {
                    "HEADING_ATTRIBUTION",
                    "EXPLICIT_RESPONSIBILITY",
                    "CUSTOMER_ACTION_CUE",
                },
            ),
            reverse=True,
        )

        print("\nTOP 10 EVIDENCE UNITS")

        for row in claim_rows[:10]:

            print(
                f"\nPage {row['page']} | "
                f"Topic coverage: {row['topic_coverage']:.2f}"
            )

            print("Heading:", row["heading_context"] or "None")
            print("Matched terms:", row["matched_topic_terms"] or "None")
            print("Attribution:", row["attribution_signal"])
            print("Diagnostic:", row["diagnostic"])
            print("Evidence:", row["evidence"])

        print("\nDIAGNOSTIC COUNTS")

        counts = {}

        for row in claim_rows:
            label = row["diagnostic"]
            counts[label] = counts.get(label, 0) + 1

        for label, count in sorted(counts.items()):
            print(f"{label}: {count}")

    report_directory = Path("reports")
    report_directory.mkdir(exist_ok=True)

    output_file = (
        report_directory / "responsibility_attribution.csv"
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
    print("Total evidence comparisons:", len(all_rows))
    print("CSV saved:", output_file)


if __name__ == "__main__":
    main()
