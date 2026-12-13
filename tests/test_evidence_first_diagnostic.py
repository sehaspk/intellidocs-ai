
from tests.test_context_aware_evidence_matching import (
    build_evidence,
    match_question,
)


def main():

    question = "How does encryption protect sensitive data?"

    evidence_units = build_evidence()
    result = match_question(question, evidence_units)

    print("=" * 75)
    print("ENCRYPTION EVIDENCE DIAGNOSTIC")
    print("=" * 75)

    print(f"Matched section: {result['predicted_section']}")
    print(f"Evidence units: {len(result['evidence'])}")

    for index, unit in enumerate(result["evidence"], start=1):

        print("\n" + "-" * 75)
        print(f"EVIDENCE {index}")
        print(f"Page: {unit.get('page')}")
        print(f"Heading: {unit.get('heading')}")
        print(f"Section: {unit.get('section_type')}")
        print(f"Type: {unit.get('evidence_type')}")
        print("Text:")
        print(unit.get("evidence"))

    print("\n" + "=" * 75)


if __name__ == "__main__":
    main()
