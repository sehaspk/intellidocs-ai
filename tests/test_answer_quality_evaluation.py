
import re
from collections import Counter

from rag.answer_generator import generate_answer
from rag.retriever import search_documents


DOCUMENT_ID = "case_study_diya"
TOP_K = 5

EVALUATION_CASES = [
    {
        "query": "What are the responsibilities of AWS customers?",
        "expected_concepts": [
            ("IAM", "identity", "access management"),
            ("application", "applications"),
            ("data",),
            ("network",),
            ("encryption",),
            ("monitoring",),
        ],
    },
    {
        "query": "IAM permissions",
        "expected_concepts": [
            ("IAM",),
            ("users",),
            ("roles",),
            ("policies",),
            ("permissions",),
            ("least privilege",),
            ("temporary credentials",),
        ],
    },
    {
        "query": "MFA",
        "expected_concepts": [
            ("multi-factor authentication", "multifactor authentication", "MFA"),
            ("authentication",),
            ("password",),
            ("second factor",),
            ("identity",),
        ],
    },
    {
        "query": "CloudTrail monitoring",
        "expected_concepts": [
            ("CloudTrail",),
            ("logs", "logging"),
            ("monitoring",),
            ("API activity", "API calls"),
            ("CloudWatch",),
        ],
    },
    {
        "query": "DDoS attacks",
        "expected_concepts": [
            ("DDoS", "denial of service"),
            ("traffic",),
            ("availability",),
            ("mitigation", "protection"),
            ("network",),
        ],
    },
    {
        "query": "How does AWS encryption protect sensitive data?",
        "expected_concepts": [
            ("encryption",),
            ("at rest",),
            ("in transit",),
            ("sensitive data", "data protection"),
            ("keys", "key management"),
        ],
    },
    {
        "query": "How should organizations manage cryptographic keys?",
        "expected_concepts": [
            ("cryptographic", "encryption"),
            ("create", "creation"),
            ("rotate", "rotation"),
            ("access",),
            ("restrict",),
            ("manage", "management"),
        ],
    },
    {
        "query": "What network security controls does AWS provide?",
        "expected_concepts": [
            ("VPC", "virtual private cloud"),
            ("security groups",),
            ("network ACL", "network access control list"),
            ("traffic",),
            ("network",),
        ],
    },
    {
        "query": "How do backups and disaster recovery protect cloud systems?",
        "expected_concepts": [
            ("backup",),
            ("disaster recovery",),
            ("restore", "restoration", "recovery"),
            ("recovery objectives",),
            ("testing", "test"),
        ],
    },
    {
        "query": "What are the steps in incident response?",
        "expected_concepts": [
            ("detect", "detection"),
            ("analyze", "analysis"),
            ("contain", "containment"),
            ("eradicate", "eradication"),
            ("recover", "recovery"),
            ("review",),
        ],
    },
    {
        "query": "What causes data breaches in cloud environments?",
        "expected_concepts": [
            ("weak credentials",),
            ("excessive permissions",),
            ("exposed storage",),
            ("vulnerable applications", "vulnerable apps"),
            ("misconfiguration",),
            ("insider threats",),
        ],
    },
    {
        "query": "What are ISO 27001 and SOC 2?",
        "expected_concepts": [
            ("ISO 27001", "ISO/IEC 27001"),
            ("SOC 2",),
            ("compliance",),
            ("audit",),
            ("security standard", "security framework"),
        ],
    },
    {
        "query": "How does security governance improve cloud security?",
        "expected_concepts": [
            ("governance",),
            ("policies", "policy"),
            ("accountability",),
            ("compliance",),
            ("configurations", "configuration"),
            ("monitoring",),
        ],
    },
    {
        "query": "How can organizations prevent phishing attacks?",
        "expected_concepts": [
            ("phishing",),
            ("awareness training", "security awareness"),
            ("suspicious links",),
            ("fake login",),
            ("MFA", "multi-factor authentication"),
            ("report", "reporting"),
        ],
    },
    {
        "query": "How should third-party cloud access be managed?",
        "expected_concepts": [
            ("third-party", "third party"),
            ("vendors", "vendor"),
            ("external access", "external applications"),
            ("permissions",),
            ("least privilege",),
            ("review", "restrict"),
        ],
    },
]


def normalize(value):
    return re.sub(r"\s+", " ", str(value or "").lower()).strip()


def get_page(metadata):
    return metadata.get("page", metadata.get("page_number", "?"))


def get_retrieved_evidence(question):
    results = search_documents(
        question,
        n_results=TOP_K,
        document_id=DOCUMENT_ID,
    )

    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]
    ids = results.get("ids") or [[]]

    evidence = []

    for index, document in enumerate(documents[0]):
        metadata = (
            metadatas[0][index]
            if index < len(metadatas[0])
            else {}
        )

        record_id = (
            ids[0][index]
            if index < len(ids[0])
            else None
        )

        evidence.append({
            "id": record_id,
            "text": document or "",
            "metadata": metadata or {},
            "source": (metadata or {}).get("source", "Unknown"),
            "page": get_page(metadata or {}),
            "document_id": (metadata or {}).get("document_id"),
        })

    return evidence


def calculate_concept_coverage(answer, expected_concepts):
    answer_text = normalize(answer)

    matched = []
    missing = []

    for alternatives in expected_concepts:
        if any(
            normalize(term) in answer_text
            for term in alternatives
        ):
            matched.append(alternatives[0])
        else:
            missing.append(alternatives[0])

    total = len(expected_concepts)

    score = (
        len(matched) / total
        if total else 0
    )

    return {
        "matched": matched,
        "missing": missing,
        "score": score,
    }


def validate_sources(sources, evidence):
    evidence_keys = {
        (
            str(item["source"]),
            str(item["page"]),
            str(item["document_id"]),
        )
        for item in evidence
    }

    valid = []
    invalid = []

    for source in sources:
        key = (
            str(source.get("source", "Unknown")),
            str(source.get("page", "?")),
            str(source.get("document_id")),
        )

        if key in evidence_keys:
            valid.append(source)
        else:
            invalid.append(source)

    return valid, invalid


def calculate_evidence_overlap(answer, evidence):
    answer_words = {
        word for word in re.findall(
            r"\b[a-zA-Z0-9]+\b",
            normalize(answer),
        )
        if len(word) >= 4
    }

    evidence_text = " ".join(
        item["text"] for item in evidence
    )

    evidence_words = {
        word for word in re.findall(
            r"\b[a-zA-Z0-9]+\b",
            normalize(evidence_text),
        )
        if len(word) >= 4
    }

    if not answer_words:
        return 0.0

    return len(answer_words & evidence_words) / len(answer_words)


def main():
    print("\nANSWER QUALITY EVALUATION")
    print("=" * 90)

    print("Document:", DOCUMENT_ID)
    print("Evaluation questions:", len(EVALUATION_CASES))
    print("Retrieval top K:", TOP_K)

    results = []

    for number, case in enumerate(EVALUATION_CASES, start=1):
        question = case["query"]

        print("\n" + "=" * 90)
        print(f"QUESTION {number}: {question}")

        try:
            evidence = get_retrieved_evidence(question)

            result = generate_answer(
                question,
                document_id=DOCUMENT_ID,
            )

            answer = result.get("answer", "")
            sources = result.get("sources", [])

            if not isinstance(answer, str):
                answer = str(answer)

            if not isinstance(sources, list):
                sources = []

            concept_result = calculate_concept_coverage(
                answer,
                case["expected_concepts"],
            )

            valid_sources, invalid_sources = validate_sources(
                sources,
                evidence,
            )

            overlap = calculate_evidence_overlap(
                answer,
                evidence,
            )

            answer_present = bool(answer.strip())

            record = {
                "question": question,
                "answer_present": answer_present,
                "source_count": len(sources),
                "valid_source_count": len(valid_sources),
                "invalid_source_count": len(invalid_sources),
                "concept_coverage": concept_result["score"],
                "evidence_overlap": overlap,
            }

            results.append(record)

            print("\nGENERATED ANSWER:")
            print(answer if answer else "[EMPTY ANSWER]")

            print("\nRETRIEVED EVIDENCE:")
            for item in evidence:
                print(
                    f"Page {item['page']} | "
                    f"Source: {item['source']}"
                )

            print("\nRETURNED CITATIONS:")
            for source in sources:
                print(
                    f"Page {source.get('page', '?')} | "
                    f"Source: {source.get('source', 'Unknown')}"
                )

            print("\nAUTOMATED CHECKS:")
            print("Answer present:", answer_present)

            print(
                "Concept coverage:",
                f"{len(concept_result['matched'])}/"
                f"{len(case['expected_concepts'])}",
                f"({concept_result['score']:.2f})",
            )

            print("Matched concepts:", concept_result["matched"])
            print("Missing concepts:", concept_result["missing"])

            print(
                "Valid citations:",
                f"{len(valid_sources)}/{len(sources)}",
            )

            if invalid_sources:
                print("Invalid citations:", invalid_sources)

            print(
                "Evidence term overlap:",
                f"{overlap:.2f}",
            )

            print("\nMANUAL REVIEW REQUIRED:")
            print("- Is the answer factually correct?")
            print("- Is the answer complete and relevant?")
            print("- Are its claims supported by the cited passages?")
            print("- Does it contain unsupported information?")

        except Exception as error:
            print("\nEVALUATION ERROR:", str(error))

            results.append({
                "question": question,
                "error": str(error),
            })

    successful = [
        item for item in results
        if "error" not in item
    ]

    print("\n" + "=" * 90)
    print("FINAL ANSWER QUALITY SUMMARY")
    print("=" * 90)

    print("Total questions:", len(EVALUATION_CASES))
    print("Successful evaluations:", len(successful))
    print("Failed evaluations:", len(results) - len(successful))

    if successful:
        count = len(successful)

        answer_rate = sum(
            item["answer_present"] for item in successful
        ) / count

        average_concept_coverage = sum(
            item["concept_coverage"] for item in successful
        ) / count

        average_evidence_overlap = sum(
            item["evidence_overlap"] for item in successful
        ) / count

        total_citations = sum(
            item["source_count"] for item in successful
        )

        valid_citations = sum(
            item["valid_source_count"] for item in successful
        )

        print(f"Answer completion rate: {answer_rate:.2f}")
        print(
            "Average concept coverage:",
            f"{average_concept_coverage:.2f}",
        )
        print(
            "Average evidence term overlap:",
            f"{average_evidence_overlap:.2f}",
        )
        print(
            "Citation integrity:",
            f"{valid_citations}/{total_citations}",
        )

    print("\nIMPORTANT:")
    print("Concept coverage is a keyword-based heuristic.")
    print("Evidence overlap does not prove factual groundedness.")
    print("Citation integrity checks source-page consistency,")
    print("not whether a citation semantically supports a claim.")
    print("Manual factual review is still required.")

    print("\nANSWER QUALITY EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
