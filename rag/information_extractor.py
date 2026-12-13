
import json
import re
import time
import ollama

from rag.summarizer import get_document_chunks
from rag.vector_store import DEFAULT_WORKSPACE_ID


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "qwen2.5:1.5b"
BATCH_SIZE = 1
MAX_EVIDENCE_WORDS = 50

EXTRACTION_CATEGORIES = [
    "entities",
    "risks",
    "recommendations",
    "security_controls"
]

ENTITY_TYPES = {
    "person",
    "organization",
    "date",
    "figure"
}


# ============================================================
# 1. PATTERNS
# ============================================================

RISK_PATTERN = re.compile(
    r"\b("
    r"risk of|risks of|risk associated|"
    r"threat|threats|"
    r"vulnerabilit(?:y|ies)|"
    r"exposed to|exposing|"
    r"attacker|attackers|"
    r"compromise|compromised|"
    r"unauthorized|unauthorised|"
    r"interception|manipulation|"
    r"data loss|data breach|"
    r"security breach|"
    r"phishing|stolen passwords?|"
    r"suspicious activity|"
    r"malicious|"
    r"weakness|weaknesses|"
    r"unintended access|"
    r"unapproved access"
    r")\b",
    re.IGNORECASE
)

RECOMMENDATION_PATTERN = re.compile(
    r"\b("
    r"should|must|ought to|"
    r"recommend(?:s|ed|ation)?|"
    r"need to|needs to|"
    r"required to|"
    r"necessary to|"
    r"ensure|"
    r"advise|suggest|propose"
    r")\b",
    re.IGNORECASE
)

# Exclude sentences describing monitoring or detection
# activities rather than actual security risks.
MONITORING_ACTIVITY_PATTERN = re.compile(
    r"^\s*"
    r"(?:regular|continuous|security|automated)?\s*"
    r"monitoring\b"
    r".*\b("
    r"identify|identifies|identifying|"
    r"detect|detects|detecting|"
    r"track|tracks|tracking|"
    r"observe|observes|observing|"
    r"recognize|recognises|recognizes|"
    r"alert|alerts|alerting"
    r")\b",
    re.IGNORECASE
)


# ============================================================
# 2. SECURITY CONTROL RULES
# ============================================================

SECURITY_CONTROL_RULES = {

    "Encryption": [
        r"\bencryption\b",
        r"\bencrypt(?:ed|ing)?\b"
    ],

    "Authentication": [
        r"\bauthentication\b",
        r"\bauthenticate\b",
        r"\bmulti.factor authentication\b",
        r"\bMFA\b"
    ],

    "Authorization": [
        r"\bauthorization\b",
        r"\bauthorisation\b"
    ],

    "Identity and Access Management": [
        r"\bIAM\b",
        r"\bidentity federation\b",
        r"\bidentity management\b"
    ],

    "Access Control": [
        r"\baccess control(?:s)?\b",
        r"\bIAM permissions?\b",
        r"\bleast.privilege\b",
        r"\bpermissions must be restricted\b",
        r"\baccess must be restricted\b",
        r"\baccess should be restricted\b",
        r"\baccess to .{1,60} should be restricted\b",
        r"\baccess to .{1,60} must be restricted\b"
    ],

    "Network Isolation": [
        r"\bnetwork isolation\b",
        r"\blogically isolated networks?\b",
        r"\blogically isolated networking\b",
        r"\bprivate network\b",
        r"\bprivate subnet\b"
    ],

    "Network Security": [
        r"\bnetwork security\b",
        r"\bnetwork ACLs?\b",
        r"\bsecurity groups?\b",
        r"\bvirtual firewalls?\b",
        r"\bnetwork controls?\b",
        r"\btraffic filtering\b",
        r"\bnetwork traffic\b"
    ],

    "Monitoring": [
        r"\bmonitoring\b",
        r"\bmonitor activity\b",
        r"\bcontinuous monitoring\b",
        r"\bCloudWatch\b",
        r"\balerting\b"
    ],

    "Logging and Auditing": [
        r"\blogging\b",
        r"\blogs should\b",
        r"\bCloudTrail\b",
        r"\bauditing\b",
        r"\baudit logs?\b",
        r"\brecords API\b"
    ],

    "Backup and Recovery": [
        r"\bbackup and recovery\b",
        r"\bregular backups?\b",
        r"\bbackups? should\b",
        r"\bbackup procedures?\b",
        r"\brecovery procedures?\b",
        r"\brestore systems\b",
        r"\brestore .{1,50} data\b"
    ],

    "Cryptographic Key Management": [
        r"\bkey management\b",
        r"\bcryptographic keys?\b",
        r"\bAWS Key Management Service\b",
        r"\bKMS\b",
        r"\brotate keys\b",
        r"\bmanage keys\b"
    ],

    "Incident Response": [
        r"\bincident response\b",
        r"\bincident.response process\b",
        r"\bincident response plan\b",
        r"\bincident response procedures\b"
    ]
}

COMPILED_CONTROL_RULES = {
    name: [
        re.compile(pattern, re.IGNORECASE)
        for pattern in patterns
    ]
    for name, patterns in SECURITY_CONTROL_RULES.items()
}


# ============================================================
# 3. DOCUMENT HEADING CLEANUP
# ============================================================

DOCUMENT_HEADINGS = [
    "Authentication and Authorization",
    "Data Encryption",
    "Network Security Controls",
    "Key Management",
    "Incident Response Procedures",
    "Typical Incident Response Process",
    "Security Awareness and Employee Training",
    "Solution to the Security Incident",
    "Monitoring and Logging",
    "Backup and Recovery",
    "Findings and Recommendations",
    "AWS Shared Responsibility Model",
    "Customer Responsibilities",
    "AWS Responsibilities",
    "Misconfigurations"
]


def clean_page_text(text):

    if not isinstance(text, str):
        return ""

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove the known PDF header.
    text = re.sub(
        r"(?im)^[ \t]*\d+\s+Cloud Security Management in "
        r"Amazon Web Services\s*\(AWS\)\s*\|\s*Page\s*\d+[ \t]*",
        "",
        text
    )

    # Remove standalone page labels.
    text = re.sub(
        r"(?im)^[ \t]*Page\s+\d+[ \t]*$",
        "",
        text
    )

    # Remove numbered and unnumbered section headings.
    for heading in DOCUMENT_HEADINGS:

        pattern = (
            r"(?im)^[ \t]*"
            r"(?:\d+(?:\.\d+)*[ \t]+)?"
            + re.escape(heading)
            + r"[ \t]*(?=\s|$)"
        )

        text = re.sub(
            pattern,
            "",
            text
        )

    # Normalize bullet characters.
    text = text.replace("•", "\n")
    text = text.replace("▪", "\n")
    text = text.replace("◦", "\n")

    # Normalize whitespace.
    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    text = re.sub(
        r"\n{2,}",
        "\n",
        text
    )

    return text.strip()


# ============================================================
# 4. TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    text = str(text).casefold()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    text = re.sub(
        r"[^\w\s]",
        "",
        text
    )

    return text.strip()


# ============================================================
# 5. SENTENCE EXTRACTION
# ============================================================

def split_sentences(text):

    text = clean_page_text(text)

    if not text:
        return []

    sentences = []

    lines = re.split(
        r"\n+|\s+(?=\d+\.\s+)",
        text
    )

    for line in lines:

        line = line.strip()

        if not line:
            continue

        parts = re.split(
            r"(?<=[.!?])\s+(?=[A-Z0-9])",
            line
        )

        for part in parts:

            part = part.strip()

            part = re.sub(
                r"^[\d]+[.)]\s*",
                "",
                part
            )

            part = re.sub(
                r"^[•▪◦\-–]\s*",
                "",
                part
            )

            if len(part.split()) < 3:
                continue

            if any(
                normalize_text(part) == normalize_text(heading)
                for heading in DOCUMENT_HEADINGS
            ):
                continue

            sentences.append(part)

    return sentences


# ============================================================
# 6. EVIDENCE VERIFICATION
# ============================================================

def verify_evidence(evidence, source_text):

    if not isinstance(evidence, str):
        return False

    evidence = evidence.strip()

    if not evidence:
        return False

    if len(evidence.split()) > MAX_EVIDENCE_WORDS:
        return False

    return (
        normalize_text(evidence)
        in normalize_text(source_text)
    )


# ============================================================
# 7. RISK EXTRACTION
# ============================================================

def extract_risks_from_text(text, page):

    results = []

    procedural_steps = re.compile(
        r"^\s*("
        r"detect|analyze|analyse|contain|"
        r"eradicate|recover|review"
        r")\s*[–—:-]",
        re.IGNORECASE
    )

    # Remove general introductory wording from the
    # extracted risk value while preserving the evidence.
    generic_introductions = [
        re.compile(
            r"^cloud services are flexible,\s*but\s+",
            re.IGNORECASE
        ),
        re.compile(
            r"^cloud computing is flexible,\s*but\s+",
            re.IGNORECASE
        )
    ]

    for sentence in split_sentences(text):

        # Exclude incident-response procedural steps.
        if procedural_steps.search(sentence):
            continue

        # Exclude monitoring/detection activity statements.
        if MONITORING_ACTIVITY_PATTERN.search(sentence):
            continue

        if not RISK_PATTERN.search(sentence):
            continue

        # Preserve the complete original sentence.
        evidence = sentence.strip()

        # Create a cleaner risk statement.
        risk_value = evidence

        for pattern in generic_introductions:

            cleaned_value = pattern.sub(
                "",
                risk_value
            )

            if cleaned_value != risk_value:
                risk_value = cleaned_value.strip()
                break

        # Avoid returning an incomplete or excessively
        # short statement after removing introductory text.
        if len(risk_value.split()) < 4:
            risk_value = evidence

        results.append({
            "value": risk_value,
            "evidence": evidence,
            "page": page
        })

    return results


# ============================================================
# 8. RECOMMENDATION EXTRACTION
# ============================================================

def extract_recommendations_from_text(text, page):

    results = []

    for sentence in split_sentences(text):

        if not RECOMMENDATION_PATTERN.search(sentence):
            continue

        if len(sentence.split()) < 5:
            continue

        results.append({
            "value": sentence,
            "evidence": sentence,
            "page": page
        })

    return results


# ============================================================
# 9. SECURITY CONTROL EXTRACTION
# ============================================================

def extract_security_controls_from_text(text, page):

    results = []

    for sentence in split_sentences(text):

        for control_name, patterns in COMPILED_CONTROL_RULES.items():

            matched = any(
                pattern.search(sentence)
                for pattern in patterns
            )

            if not matched:
                continue

            results.append({
                "value": control_name,
                "evidence": sentence,
                "page": page
            })

    return results


# ============================================================
# 10. ENTITY EXTRACTION PROMPT
# ============================================================

def build_entity_prompt(text, page):

    return f"""
Extract explicitly named entities from this document text.

Return JSON in this format:

{{
    "entities": [
        {{
            "type": "organization",
            "value": "Amazon VPC",
            "evidence": "Amazon VPC",
            "page": {page}
        }}
    ]
}}

Allowed entity types:
- person
- organization
- date
- figure

Rules:
1. Extract explicitly named organizations and named services.
2. Include cloud services, software and security products.
3. Evidence must be copied exactly from the document.
4. The entity name itself may be its evidence.
5. Do not return generic concepts as entities.
6. Do not invent names.
7. Use page number {page}.
8. Return an empty array if no entities exist.
9. Return valid JSON only.

DOCUMENT TEXT:

{text}
"""


# ============================================================
# 11. DETERMINISTIC AWS ENTITY EXTRACTION
# ============================================================

KNOWN_AWS_ENTITIES = [
    "Amazon Web Services",
    "AWS Identity and Access Management",
    "AWS Key Management Service",
    "Amazon CloudWatch",
    "Amazon CloudTrail",
    "Amazon VPC",
    "Amazon RDS",
    "Amazon EC2",
    "Amazon S3",
    "AWS CloudTrail",
    "AWS IAM",
    "AWS KMS",
    "CloudTrail",
    "CloudWatch"
]


def extract_known_entities(text, page):

    results = []

    for entity_name in KNOWN_AWS_ENTITIES:

        pattern = re.compile(
            r"\b" + re.escape(entity_name) + r"\b",
            re.IGNORECASE
        )

        for match in pattern.finditer(text):

            evidence = match.group(0)

            results.append({
                "type": "organization",
                "value": evidence,
                "evidence": evidence,
                "page": page
            })

    return results


# ============================================================
# 12. ENTITY JSON PARSING AND EXTRACTION
# ============================================================

def parse_entity_json(raw_output):

    if not isinstance(raw_output, str):
        return None

    raw_output = raw_output.strip()

    if not raw_output:
        return None

    # Remove Markdown code fences.
    raw_output = re.sub(
        r"^```(?:json)?\s*",
        "",
        raw_output,
        flags=re.IGNORECASE
    )

    raw_output = re.sub(
        r"\s*```$",
        "",
        raw_output
    )

    # First attempt: parse the complete response.
    try:

        result = json.loads(raw_output)

        if isinstance(result, dict):
            return result

    except json.JSONDecodeError:
        pass

    # Second attempt: locate a JSON object.
    start = raw_output.find("{")
    end = raw_output.rfind("}")

    if start == -1 or end <= start:
        return None

    candidate = raw_output[start:end + 1]

    try:

        result = json.loads(candidate)

        if isinstance(result, dict):
            return result

    except json.JSONDecodeError:
        return None

    return None


def request_entity_response(prompt, page):

    for attempt in range(2):

        try:

            response = ollama.chat(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                format="json",
                options={
                    "temperature": 0,
                    "num_predict": 1000
                }
            )

            raw_output = (
                response.get("message", {})
                .get("content", "")
                .strip()
            )

            result = parse_entity_json(raw_output)

            if result is not None:

                entities = result.get("entities", [])

                if isinstance(entities, list):
                    return entities

            print(
                f"Invalid entity JSON on page {page} "
                f"(attempt {attempt + 1}/2).",
                flush=True
            )

        except Exception as exc:

            print(
                f"Entity extraction request failed on page {page} "
                f"(attempt {attempt + 1}/2): {exc}",
                flush=True
            )

    print(
        f"Using deterministic entity extraction for page {page}.",
        flush=True
    )

    return []


def extract_entities_from_text(text, page):

    cleaned_text = clean_page_text(text)

    prompt = build_entity_prompt(
        cleaned_text,
        page
    )

    entities = request_entity_response(
        prompt,
        page
    )

    validated = []

    for item in entities:

        if not isinstance(item, dict):
            continue

        value = item.get("value")
        evidence = item.get("evidence")
        entity_type = item.get("type")

        if not all(
            isinstance(field, str) and field.strip()
            for field in [value, evidence, entity_type]
        ):
            continue

        entity_type = entity_type.strip().lower()

        if entity_type not in ENTITY_TYPES:
            continue

        if not verify_evidence(evidence, text):
            continue

        if normalize_text(value) not in normalize_text(evidence):
            continue

        validated.append({
            "type": entity_type,
            "value": value.strip(),
            "evidence": evidence.strip(),
            "page": page
        })

    # Supplement Qwen results with explicitly named
    # AWS services found using exact text matching.
    validated.extend(
        extract_known_entities(
            text,
            page
        )
    )

    return merge_duplicate_items(
        validated,
        "entities"
    )


# ============================================================
# 13. MERGE DUPLICATES
# ============================================================

def merge_duplicate_items(items, category):

    merged = {}

    for item in items:

        value_key = normalize_text(item["value"])

        if category == "entities":

            key = (
                item.get("type", ""),
                value_key
            )

        elif category == "security_controls":

            key = value_key

        else:

            key = (
                value_key,
                normalize_text(item["evidence"])
            )

        pages = item.get(
            "pages",
            [item["page"]]
        )

        evidence_list = item.get(
            "evidence_list",
            [item["evidence"]]
        )

        if key not in merged:

            merged[key] = {
                **item,
                "pages": list(pages),
                "evidence_list": list(evidence_list)
            }

        else:

            existing = merged[key]

            for page in pages:

                if page not in existing["pages"]:
                    existing["pages"].append(page)

            for evidence in evidence_list:

                if evidence not in existing["evidence_list"]:
                    existing["evidence_list"].append(evidence)

    return list(merged.values())


# ============================================================
# 14. EXTRACT ONE BATCH
# ============================================================

def extract_batch(chunks):

    results = {
        category: []
        for category in EXTRACTION_CATEGORIES
    }

    source_by_page = {
        int(chunk["page"]): chunk["text"]
        for chunk in chunks
    }

    for chunk in chunks:

        page = int(chunk["page"])
        source_text = chunk["text"]

        results["risks"].extend(
            extract_risks_from_text(
                source_text,
                page
            )
        )

        results["recommendations"].extend(
            extract_recommendations_from_text(
                source_text,
                page
            )
        )

        results["security_controls"].extend(
            extract_security_controls_from_text(
                source_text,
                page
            )
        )

        results["entities"].extend(
            extract_entities_from_text(
                source_text,
                page
            )
        )

    # Verify all evidence against the original source.
    for category in EXTRACTION_CATEGORIES:

        verified = []

        for item in results[category]:

            page = item["page"]

            source_text = source_by_page.get(
                page,
                ""
            )

            if verify_evidence(
                item["evidence"],
                source_text
            ):
                verified.append(item)

        results[category] = merge_duplicate_items(
            verified,
            category
        )

    return results


# ============================================================
# 15. MAIN DOCUMENT EXTRACTION
# ============================================================

def extract_document_information(
    document_id,
    workspace_id=DEFAULT_WORKSPACE_ID
):

    print(
        "\nRetrieving document chunks...",
        flush=True
    )

    chunks = get_document_chunks(
        document_id,
        workspace_id=workspace_id
    )

    print(
        f"Retrieved {len(chunks)} chunks.",
        flush=True
    )

    extracted_results = {
        category: []
        for category in EXTRACTION_CATEGORIES
    }

    total_batches = (
        len(chunks) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    total_start = time.time()

    for start in range(0, len(chunks), BATCH_SIZE):

        batch_number = start // BATCH_SIZE + 1

        batch = chunks[
            start:start + BATCH_SIZE
        ]

        print(
            f"\nProcessing batch {batch_number}/{total_batches}...",
            flush=True
        )

        batch_start = time.time()

        try:

            batch_results = extract_batch(batch)

        except Exception as exc:

            print(
                f"Batch {batch_number} failed: {exc}",
                flush=True
            )

            raise

        elapsed = time.time() - batch_start

        for category in EXTRACTION_CATEGORIES:

            extracted_results[category].extend(
                batch_results[category]
            )

        print(
            f"Completed in {elapsed:.2f} seconds.",
            flush=True
        )

        print(
            "Extracted: "
            + ", ".join(
                f"{category}: {len(batch_results[category])}"
                for category in EXTRACTION_CATEGORIES
            ),
            flush=True
        )

    # Merge duplicates across the entire document.
    for category in EXTRACTION_CATEGORIES:

        extracted_results[category] = merge_duplicate_items(
            extracted_results[category],
            category
        )

    total_elapsed = time.time() - total_start

    print(
        f"\nExtraction completed in {total_elapsed:.2f} seconds.",
        flush=True
    )

    return {
        "document_id": document_id,
        "workspace_id": workspace_id,
        "total_chunks": len(chunks),
        "entities": extracted_results["entities"],
        "risks": extracted_results["risks"],
        "recommendations": extracted_results["recommendations"],
        "security_controls": extracted_results["security_controls"]
    }
