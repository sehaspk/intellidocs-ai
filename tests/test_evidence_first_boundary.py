
from tests.test_context_aware_evidence_matching import (
    build_evidence,
    match_question,
)


QUESTIONS = [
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


def main():

    print("=" * 75)
    print("EVIDENCE-FIRST NEGATIVE QUESTION EVALUATION")
    print("=" * 75)

    evidence_units = build_evidence()

    print(f"\nEvidence units loaded: {len(evidence_units)}")

    false_matches = 0

    for index, question in enumerate(QUESTIONS, start=1):

        result = match_question(question, evidence_units)

        matched = (
            result["predicted_section"] is not None
            and len(result["evidence"]) > 0
        )

        if matched:
            false_matches += 1

        print(f"\nTEST {index}: {question}")
        print(f"Predicted section: {result['predicted_section']}")
        print(f"Evidence units returned: {len(result['evidence'])}")
        print(f"Result: {'FALSE MATCH' if matched else 'CORRECT REJECTION'}")

    print("\n" + "=" * 75)
    print("FINAL RESULTS")
    print("=" * 75)

    print(f"Total questions: {len(QUESTIONS)}")
    print(f"False matches: {false_matches}")
    print(f"Correct rejections: {len(QUESTIONS) - false_matches}")

    accuracy = (
        (len(QUESTIONS) - false_matches)
        / len(QUESTIONS)
        * 100
    )

    print(f"Correct rejection rate: {accuracy:.2f}%")
    print("=" * 75)


if __name__ == "__main__":
    main()
