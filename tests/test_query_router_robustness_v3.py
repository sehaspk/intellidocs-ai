
import re
from collections import Counter


def is_responsibility_query(query):
    text = query.lower()
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    patterns = [
        # Explicit responsibility wording
        r"\bresponsibilities of (?:aws )?customers?\b",
        r"\bresponsibility of (?:aws )?customers?\b",
        r"\b(?:aws )?customer responsibilities\b",
        r"\b(?:aws )?customers? responsibilities\b",
        r"\b(?:aws )?customers? are responsible for\b",
        r"\b(?:aws )?customers? responsible for\b",
        r"\bwhat responsibilities do (?:aws )?customers? have\b",
        r"\bwhat (?:security )?obligations do (?:aws )?customers? have\b",

        # Possessive forms
        r"\bcustomer s (?:responsibility|responsibilities)\b",
        r"\bcustomer s (?:obligation|obligations|duties)\b",
        r"\bcustomers s (?:responsibility|responsibilities)\b",

        # Customer duties and obligations
        r"\bcustomer (?:duties|obligations)\b",
        r"\b(?:aws )?customers? (?:duties|obligations)\b",
        r"\bcustomer side of (?:the )?(?:shared )?responsibility\b",
        r"\bcustomer side of cloud security\b",
        r"\bcustomer-owned security\b",
        r"\bwhich security duties belong to (?:the )?(?:cloud )?customer\b",

        # What customers must do
        r"\bwhat (?:must|should|do) (?:aws )?customers? "
        r"(?:do|secure|protect|manage|configure)\b",
        r"\bwhat do customers need to\b",
        r"\bwhat must customers\b",
        r"\bwhat should customers\b",
        r"\bwhat (?:must|should) (?:we|i) "
        r"(?:secure|protect|manage|configure) ourselves\b",
        r"\bwhat does (?:the )?customer need to take care of\b",
        r"\bwhat is (?:the )?customer expected to manage\b",
        r"\bwhat is (?:the )?customer accountable for\b",

        # Security activities and work handled by customers
        r"\bwhat (?:security )?(?:activities|tasks|work) "
        r"are handled by (?:the )?customer\b",
        r"\bwhat (?:security )?work must (?:the )?(?:aws )?user perform\b",
        r"\bwhich parts of (?:aws|cloud) security "
        r"are managed by (?:the )?customer\b",
        r"\bwho handles security of customer-configured resources\b",

        # What the user must manage themselves
        r"\bwhat are our responsibilities in aws\b",
        r"\bwhat must we manage ourselves in aws\b",
        r"\bwhat do we need to secure ourselves in aws\b",

        # Responsibility allocation
        r"\bwho is responsible for .{0,80}\b(?:aws|cloud|cloud security)\b",
        r"\bwhich security tasks fall to customers\b",
        r"\bwhich tasks are the customer s responsibility\b",
        r"\bwhich tasks are the customers responsibility\b",
        r"\bwhich tasks belong to customers\b",
    ]

    return any(re.search(pattern, text) for pattern in patterns)


TEST_CASES = [
    # Positive: explicit responsibility questions
    ("What are the responsibilities of AWS customers?", True),
    ("What are AWS customer responsibilities?", True),
    ("What are the customer's obligations for cloud security?", True),
    ("Which tasks are the customer's responsibility?", True),
    ("What are the customers responsibilities in AWS?", True),
    ("Explain customer duties in AWS security.", True),
    ("What responsibilities do AWS customers have?", True),
    ("What security obligations do AWS customers have?", True),

    # Positive: varied natural-language paraphrases
    ("What must AWS customers do to secure their environment?", True),
    ("What should customers protect in AWS?", True),
    ("Which security tasks fall to customers?", True),
    ("What must we manage ourselves in AWS?", True),
    ("What do we need to secure ourselves in AWS?", True),
    ("What should AWS customers configure and manage?", True),
    ("Which tasks belong to customers in cloud security?", True),
    ("What security activities are handled by the customer?", True),
    ("What does the customer need to take care of in AWS?", True),
    ("What security work must the AWS user perform?", True),
    ("What is the customer expected to manage in the cloud?", True),
    ("Which parts of cloud security are managed by the customer?", True),

    # Positive: shared responsibility and allocation
    ("Who is responsible for securing cloud infrastructure in AWS?", True),
    ("Explain the customer side of the shared responsibility model.", True),
    ("What are our responsibilities in AWS?", True),
    ("Which tasks are the customers responsibility?", True),
    ("In AWS, what is the customer accountable for?", True),
    ("Which security duties belong to the cloud customer?", True),
    ("Who handles security of customer-configured resources?", True),

    # Negative: ordinary technical questions
    ("IAM permissions", False),
    ("How does MFA protect AWS accounts?", False),
    ("CloudTrail monitoring", False),
    ("What network security controls does AWS provide?", False),
    ("How does AWS encryption protect sensitive data?", False),
    ("How should organizations manage cryptographic keys?", False),
    ("What causes data breaches in cloud environments?", False),
    ("How can organizations prevent phishing attacks?", False),
    ("What are ISO 27001 and SOC 2?", False),
    ("How does security governance improve cloud security?", False),
    ("How should third-party cloud access be managed?", False),
    ("Explain how Security Groups work.", False),
    ("What is the purpose of AWS IAM?", False),
    ("How does CloudTrail record API activity?", False),

    # Negative: customer references without responsibility intent
    ("How do I contact AWS customer support?", False),
    ("How do AWS customers create an account?", False),
    ("What services does AWS provide for application security?", False),
    ("How many customers use AWS?", False),
    ("Can customers access AWS from mobile devices?", False),
    ("What is the AWS customer console?", False),

    # Negative: AWS provider responsibilities
    ("What are the responsibilities of AWS as a cloud provider?", False),
    ("What is AWS responsible for securing?", False),
    ("Which infrastructure components does AWS manage?", False),
    ("Who maintains the physical AWS data centers?", False),

    # Negative: responsibility words, different subject
    ("What are the responsibilities of database administrators?", False),
    ("Who is responsible for employee training?", False),
    ("What are the security team's obligations?", False),
    ("What responsibilities do application developers have?", False),
]


def main():
    print("\nQUERY ROUTER ROBUSTNESS EVALUATION V4")
    print("=" * 90)

    results = []

    for index, (query, expected) in enumerate(TEST_CASES, start=1):
        predicted = is_responsibility_query(query)

        if predicted and expected:
            outcome = "TRUE_POSITIVE"
        elif predicted and not expected:
            outcome = "FALSE_POSITIVE"
        elif not predicted and expected:
            outcome = "FALSE_NEGATIVE"
        else:
            outcome = "TRUE_NEGATIVE"

        results.append({
            "query": query,
            "expected": expected,
            "predicted": predicted,
            "outcome": outcome,
        })

        print(f"\n{index}. {query}")
        print(f"   Expected:  {expected}")
        print(f"   Predicted: {predicted}")
        print(f"   Result:    {outcome}")

    counts = Counter(row["outcome"] for row in results)

    tp = counts["TRUE_POSITIVE"]
    fp = counts["FALSE_POSITIVE"]
    tn = counts["TRUE_NEGATIVE"]
    fn = counts["FALSE_NEGATIVE"]

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    accuracy = (tp + tn) / len(results)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print("\n" + "=" * 90)
    print("CONFUSION MATRIX")
    print("=" * 90)
    print(f"Total queries:   {len(results)}")
    print(f"True positives:  {tp}")
    print(f"False positives: {fp}")
    print(f"True negatives:  {tn}")
    print(f"False negatives: {fn}")

    print("\nCLASSIFICATION METRICS")
    print("-" * 50)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 score:  {f1:.4f}")

    print("\nMISCLASSIFIED QUERIES")
    print("-" * 50)

    errors = [
        row for row in results
        if row["expected"] != row["predicted"]
    ]

    if not errors:
        print("No classification errors in this test set.")
    else:
        for row in errors:
            print(f"\n{row['outcome']}: {row['query']}")

    print("\n" + "=" * 90)
    print("EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
