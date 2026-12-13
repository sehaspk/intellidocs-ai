
import re

from tests.test_context_aware_evidence_extraction import (
    load_target_pages,
    extract_context_aware_units,
)


QUESTION_RULES = {
    "CUSTOMER_RESPONSIBILITIES": [
        r"\baws customers?\b.*\b(responsib|dut|must|secure|protect|configure|task)",
        r"\b(responsib|dut|must|secure|protect|configure|task)\b.*\baws customers?\b",
        r"\bcustomer responsibilities\b",
        r"\bcustomer duties\b",
        r"\bwhat must an aws customer\b",
        r"\btasks? belong to the customer\b",
        r"\bsecurity duties\b.*\b(remain|left|belong)\b.*\b(organization|company|business)\b",
        r"\b(responsibilities|duties)\b.*\b(remain|left)\b.*\b(organization|company)\b",
        r"\b(company|organization|business)\b.*\btake responsibility\b.*\baws\b",
        r"\b(company|organization|business)\b.*\b(responsible for)\b.*\b(aws|cloud)\b",
        r"\b(when|while|after)\b.*\b(using|migrating to|moving to)\b.*\baws\b.*\b(responsib|dut|secure|protect)\b",
    ],

    "AWS_RESPONSIBILITIES": [
        r"\bwhat is aws responsible for\b",
        r"\baws responsibilities\b",
        r"\baws duties\b",
        r"\bsecurity tasks belong to aws\b",
        r"\bwhat does aws manage\b",
        r"\bwhat must aws secure\b",
        r"\bprovider\b.*\b(maintain|maintained|manages?|looks after|responsible)\b.*\b(physical|hardware|infrastructure|facilities)\b",
        r"\b(maintain|maintained|manages?|looks after)\b.*\b(physical facilities|cloud hardware|underlying infrastructure)\b",
        r"\b(physical facilities|underlying cloud hardware|physical data centers)\b",
        r"\bwho\b.*\b(looks after|maintains|manages)\b.*\b(physical|hardware|infrastructure)\b",

        # Provider-maintained cloud environment wording
        r"\bparts?\b.*\bcloud environment\b.*\bmaintained\b.*\bprovider\b",
        r"\bcloud environment\b.*\bmaintained\b.*\bprovider\b",
    ],

    "INCIDENT_RESPONSE": [
        r"\bincident response\b",
        r"\bresponding to a security incident\b",
        r"\bsteps when a security incident\b",
        r"\bsecurity incident response process\b",
        r"\bincident handling process\b",
        r"\brespond to a security incident\b",
        r"\bsecurity alert\b.*\b(confirm|confirmed|confirmation)\b",
        r"\bresponse team\b.*\b(actions?|take|should)\b",
        r"\b(handle|handling|manage|managing)\b.*\bcybersecurity event\b",
        r"\brecover\b.*\bcybersecurity event\b",
        r"\bcybersecurity event\b.*\b(handle|manage|recover|response)\b",
        r"\bcontain\b.*\b(recover|security event|cybersecurity)\b",
    ],

    "SECURITY_AWARENESS": [
        r"\bsecurity awareness\b",
        r"\bemployee training\b",
        r"\bprevent phishing\b",
        r"\brecognize phishing\b",
        r"\btrain employees\b",
        r"\bphishing awareness\b",
        r"\bwhat training should employees\b",
        r"\btraining.*employees\b",
        r"\bstaff\b.*\b(learn|trained|training|identify|recognize)\b.*\b(social engineering|phishing|fraudulent messages)\b",
        r"\b(social engineering|phishing)\b.*\b(staff|employees|workers)\b",
        r"\bemployees\b.*\b(know|learn|understand)\b.*\b(avoid|identify|recognize)\b.*\b(fraudulent|fake|suspicious)\b",
        r"\b(fraudulent messages|fake messages|suspicious messages)\b",
        r"\bworkers\b.*\b(recognize|identify)\b.*\b(phishing|social engineering)\b",
    ],

    "ENCRYPTION": [
        r"\bencryption\b.*\b(protect|data|information|sensitive|stored|transit)\b",
        r"\b(protect|secure)\b.*\b(encryption|encrypted data)\b",
        r"\bencryption at rest\b",
        r"\bencryption in transit\b",
        r"\bhow does encryption\b",
        r"\bstored information\b.*\b(protect|secure|encryption)\b",
        r"\b(protect|secure)\b.*\bstored information\b",
        r"\binformation\b.*\btravels across networks\b",
        r"\bwhile it travels across networks\b",
        r"\bstored\b.*\b(database records|records|backups)\b.*\b(confidential|confidentiality|encrypted)\b",
        r"\b(database records|records|backups)\b.*\b(kept|remain|stay)\b.*\bconfidential\b",
        r"\bconfidential information\b.*\b(network communication|network communications|communication)\b",
        r"\b(network communication|network communications)\b.*\b(confidential|protect|secure)\b",
    ],

    "NETWORK_SECURITY": [
        r"\bnetwork security controls\b",
        r"\bnetwork access control lists\b",
        r"\bnetwork acls\b",
        r"\bsecurity groups\b",
        r"\bnetwork traffic filtering\b",
        r"\bnetwork protections\b",
        r"\bnetwork controls\b",
        r"\bvirtual private cloud\b",
        r"\baws vpc\b",
        r"\b(inbound|outbound)\b.*\btraffic\b.*\b(cloud resources|resources|controlled|control|filter)\b",
        r"\btraffic\b.*\b(allowed or blocked|allowed|blocked|filtering|control)\b",
        r"\b(mechanisms|controls|rules)\b.*\b(network traffic|traffic)\b.*\b(allowed|blocked|control)\b",
        r"\bwhich\b.*\b(network traffic|traffic)\b.*\b(allowed|blocked)\b",
    ],
}


COMPILED_RULES = {
    section: [
        re.compile(pattern, re.IGNORECASE)
        for pattern in patterns
    ]
    for section, patterns in QUESTION_RULES.items()
}


SECTION_MAPPING = {
    "CUSTOMER_RESPONSIBILITIES": ["CUSTOMER_RESPONSIBILITIES"],
    "AWS_RESPONSIBILITIES": ["AWS_RESPONSIBILITIES"],
    "INCIDENT_RESPONSE": ["INCIDENT_RESPONSE"],
    "SECURITY_AWARENESS": ["SECURITY_AWARENESS"],
    "ENCRYPTION": [
        "ENCRYPTION_GENERAL",
        "ENCRYPTION_AT_REST",
        "ENCRYPTION_IN_TRANSIT",
    ],
    "NETWORK_SECURITY": [
        "NETWORK_SECURITY",
        "SECURITY_GROUPS",
        "NETWORK_ACLS",
    ],
}


POSITIVE_CASES = [
    ("What are AWS customers responsible for?", "CUSTOMER_RESPONSIBILITIES"),
    ("List the duties AWS customers must perform.", "CUSTOMER_RESPONSIBILITIES"),
    ("What must an AWS customer secure?", "CUSTOMER_RESPONSIBILITIES"),
    ("What is AWS responsible for?", "AWS_RESPONSIBILITIES"),
    ("Which security tasks belong to AWS?", "AWS_RESPONSIBILITIES"),
    ("What does AWS manage in the shared responsibility model?", "AWS_RESPONSIBILITIES"),
    ("What are the steps in incident response?", "INCIDENT_RESPONSE"),
    ("How should an organization respond to a security incident?", "INCIDENT_RESPONSE"),
    ("Explain the security incident response process.", "INCIDENT_RESPONSE"),
    ("How can employees prevent phishing attacks?", "SECURITY_AWARENESS"),
    ("What training should employees receive?", "SECURITY_AWARENESS"),
    ("How can workers recognize phishing messages?", "SECURITY_AWARENESS"),
    ("How does encryption protect sensitive data?", "ENCRYPTION"),
    ("How is stored information protected using encryption?", "ENCRYPTION"),
    ("What protects information while it travels across networks?", "ENCRYPTION"),
    ("What network security controls are available?", "NETWORK_SECURITY"),
    ("How do security groups control network access?", "NETWORK_SECURITY"),
    ("What are network ACLs used for?", "NETWORK_SECURITY"),
]


NEGATIVE_CASES = [
    "What is the monthly cost of AWS services?",
    "How many AWS regions are available?",
    "What is the difference between EC2 and S3?",
    "What are ISO 27001 and SOC 2?",
    "How does AWS CloudTrail work?",
    "What causes data breaches in cloud environments?",
    "How should third-party cloud access be managed?",
    "What is the purpose of MFA?",
    "How do backups support disaster recovery?",
    "What is the purpose of cloud governance?",
    "How does an organization calculate cloud expenditure?",
    "What is the difference between public and private clouds?",
]


def classify_question(question):
    normalized = re.sub(
        r"\s+",
        " ",
        (question or "").lower().strip(),
    )

    if not normalized:
        return None

    matches = []

    for section, patterns in COMPILED_RULES.items():
        if any(pattern.search(normalized) for pattern in patterns):
            matches.append(section)

    if len(matches) != 1:
        return None

    return matches[0]


def build_evidence():
    records = load_target_pages()
    all_units = []

    for record in records:
        units = extract_context_aware_units(
            record["text"],
            record["page"],
            record["source"],
            record["document_id"],
        )
        all_units.extend(units)

    return all_units


def match_question(question, evidence_units):
    predicted_section = classify_question(question)

    if predicted_section is None:
        return {
            "predicted_section": None,
            "evidence": [],
        }

    allowed_sections = SECTION_MAPPING[predicted_section]

    selected = [
        unit
        for unit in evidence_units
        if unit["section_type"] in allowed_sections
    ]

    return {
        "predicted_section": predicted_section,
        "evidence": selected,
    }


def main():
    print("=" * 75)
    print("CONTEXT-AWARE QUESTION-TO-EVIDENCE ROBUSTNESS TEST")
    print("=" * 75)

    evidence_units = build_evidence()
    print(f"\nTotal extracted evidence units: {len(evidence_units)}")

    positive_passes = 0
    negative_passes = 0

    print("\nPOSITIVE QUESTION TESTS")

    for index, (question, expected) in enumerate(POSITIVE_CASES, 1):
        result = match_question(question, evidence_units)

        passed = (
            result["predicted_section"] == expected
            and len(result["evidence"]) > 0
        )

        positive_passes += int(passed)

        print(f"\nTEST {index}: {question}")
        print(f"Expected: {expected}")
        print(f"Predicted: {result['predicted_section']}")
        print(f"Evidence units: {len(result['evidence'])}")
        print(f"Result: {'PASS' if passed else 'FAIL'}")

    print("\nNEGATIVE QUESTION TESTS")

    for index, question in enumerate(NEGATIVE_CASES, 1):
        result = match_question(question, evidence_units)

        passed = (
            result["predicted_section"] is None
            and len(result["evidence"]) == 0
        )

        negative_passes += int(passed)

        print(f"\nNEGATIVE TEST {index}: {question}")
        print(f"Predicted: {result['predicted_section']}")
        print(f"Evidence units: {len(result['evidence'])}")
        print(f"Result: {'PASS' if passed else 'FAIL'}")

    total = len(POSITIVE_CASES) + len(NEGATIVE_CASES)
    passed_total = positive_passes + negative_passes

    print("\n" + "=" * 75)
    print("FINAL EVALUATION")
    print("=" * 75)
    print(f"Positive tests: {positive_passes}/{len(POSITIVE_CASES)}")
    print(f"Negative tests: {negative_passes}/{len(NEGATIVE_CASES)}")
    print(f"Total passed: {passed_total}/{total}")
    print(f"Pass rate: {passed_total / total * 100:.2f}%")
    print(f"False acceptances: {len(NEGATIVE_CASES) - negative_passes}")
    print(f"Missed relevant questions: {len(POSITIVE_CASES) - positive_passes}")
    print("=" * 75)


if __name__ == "__main__":
    main()
