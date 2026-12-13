
import re
import unicodedata


TEST_CASES = [
    # CUSTOMER RESPONSIBILITIES
    ("Who protects AWS account credentials?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who configures IAM permissions?", "CUSTOMER_RESPONSIBILITIES"),
    ("What must customers do to secure operating systems?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who protects application data in AWS?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who configures customer network controls?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who enables encryption for customer data?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who monitors activity and responds to security events?", "CUSTOMER_RESPONSIBILITIES"),
    ("What are the customer's cloud security obligations?", "CUSTOMER_RESPONSIBILITIES"),
    ("Which tasks must the AWS customer perform?", "CUSTOMER_RESPONSIBILITIES"),
    ("What security controls are tenants expected to configure?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who manages access permissions on the customer side?", "CUSTOMER_RESPONSIBILITIES"),
    ("What is the customer responsible for securing?", "CUSTOMER_RESPONSIBILITIES"),
    ("Which duties belong to AWS customers?", "CUSTOMER_RESPONSIBILITIES"),
    ("What must organizations configure themselves in AWS?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who handles security within customer applications?", "CUSTOMER_RESPONSIBILITIES"),

    # AWS RESPONSIBILITIES
    ("Who protects AWS physical data centers?", "AWS_RESPONSIBILITIES"),
    ("Who maintains the underlying hardware?", "AWS_RESPONSIBILITIES"),
    ("Who secures the infrastructure supporting AWS services?", "AWS_RESPONSIBILITIES"),
    ("Who is responsible for security of the cloud?", "AWS_RESPONSIBILITIES"),
    ("What does AWS manage in its data centers?", "AWS_RESPONSIBILITIES"),
    ("Who maintains the physical servers used by AWS?", "AWS_RESPONSIBILITIES"),
    ("Which infrastructure tasks belong to AWS?", "AWS_RESPONSIBILITIES"),
    ("Who secures the cloud platform itself?", "AWS_RESPONSIBILITIES"),
    ("What are AWS's infrastructure responsibilities?", "AWS_RESPONSIBILITIES"),
    ("Who manages physical facilities and networking hardware?", "AWS_RESPONSIBILITIES"),
    ("What does the cloud provider maintain?", "AWS_RESPONSIBILITIES"),
    ("Who is responsible for the security of AWS infrastructure?", "AWS_RESPONSIBILITIES"),
    ("Who operates the physical infrastructure?", "AWS_RESPONSIBILITIES"),
    ("Which security tasks are handled by AWS itself?", "AWS_RESPONSIBILITIES"),
    ("Who maintains the host operating system and virtualization layer?", "AWS_RESPONSIBILITIES"),

    # GENERAL
    ("What is the AWS Shared Responsibility Model?", "GENERAL"),
    ("Explain the difference between security of the cloud and security in the cloud.", "GENERAL"),
    ("What is IAM in AWS?", "GENERAL"),
    ("How does encryption work?", "GENERAL"),
    ("What are the benefits of CloudTrail?", "GENERAL"),
    ("Explain the AWS cloud security architecture.", "GENERAL"),
    ("What is a physical data center?", "GENERAL"),
    ("Compare AWS and customer security responsibilities.", "GENERAL"),
    ("What are the common causes of cloud data breaches?", "GENERAL"),
    ("How does AWS billing work?", "GENERAL"),
    ("What is the difference between Security Groups and Network ACLs?", "GENERAL"),
    ("What security services are available in AWS?", "GENERAL"),
    ("Explain disaster recovery in cloud computing.", "GENERAL"),
    ("What is the purpose of ISO 27001?", "GENERAL"),
    ("Describe the AWS compliance framework.", "GENERAL"),

    # ADDITIONAL CHALLENGE CASES
    ("Who is accountable for configuring access policies?", "CUSTOMER_RESPONSIBILITIES"),
    ("Which party secures information stored in its applications?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who handles encryption configuration for workloads?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who investigates suspicious activity in a customer account?", "CUSTOMER_RESPONSIBILITIES"),
    ("What does a tenant need to configure after deploying a virtual machine?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who patches customer-managed operating systems?", "CUSTOMER_RESPONSIBILITIES"),
    ("Who manages the security of the physical server fleet?", "AWS_RESPONSIBILITIES"),
    ("Who operates the facilities that host AWS infrastructure?", "AWS_RESPONSIBILITIES"),
    ("Who maintains virtualization technology beneath cloud instances?", "AWS_RESPONSIBILITIES"),
    ("Which party is responsible for the cloud's physical network?", "AWS_RESPONSIBILITIES"),
    ("Who manages the hardware layer of the cloud?", "AWS_RESPONSIBILITIES"),
    ("What infrastructure does the provider maintain?", "AWS_RESPONSIBILITIES"),
    ("How does IAM control access?", "GENERAL"),
    ("What is the purpose of encryption at rest?", "GENERAL"),
    ("What are the security features of AWS data centers?", "GENERAL"),
]


LABELS = [
    "CUSTOMER_RESPONSIBILITIES",
    "AWS_RESPONSIBILITIES",
    "GENERAL",
]


CUSTOMER_PARTY_PATTERNS = [
    r"\bcustomer(?:s)?\b",
    r"\btenant(?:s)?\b",
    r"\bclient(?:s)?\b",
    r"\bcustomer side\b",
    r"\buser side\b",
    r"\bworkload owner\b",
    r"\baccount owner\b",
]


AWS_PARTY_PATTERNS = [
    r"\baws itself\b",
    r"\baws(?:'s)? responsibilities\b",
    r"\bcloud provider\b",
    r"\bprovider\b",
    r"\bsecurity of the cloud\b",
    r"\baws manage\b",
    r"\baws maintains?\b",
    r"\baws operates?\b",
    r"\baws provides?\b",
    r"\baws secures?\b",
    r"\baws handles?\b",
]


# Customer-side technical topics.
# Avoid broad virtual-machine and cloud-instance patterns:
# those can also appear in AWS infrastructure questions.
CUSTOMER_DOMAIN_PATTERNS = [
    r"\bcredentials?\b",
    r"\bidentit(?:y|ies)\b",
    r"\biam\b",
    r"\baccess\b",
    r"\bpermissions?\b",
    r"\bpolicies\b",
    r"\bapplication(?:s)?\b",
    r"\bapplication[- ]level\b",
    r"\bcustomer data\b",
    r"\bnetwork controls?\b",
    r"\bencryption\b",
    r"\bsecurity events?\b",
    r"\bsuspicious activity\b",
    r"\blogin activity\b",
    r"\baccount access\b",
    r"\bsecurity controls?\b",
    r"\bcustomer managed\b",
    r"\bworkloads?\b",
    r"\bpatch(?:es|ing)?\b",
    r"\busers?\b",
    r"\bfirewalls?\b",

    # Narrow software and guest operating-system signals
    r"\bsoftware\b",
    r"\binstalled software\b",
    r"\bdeployed software\b",
    r"\bsoftware vulnerabilities\b",
    r"\bvulnerabilit(?:y|ies)\b",
    r"\bguest operating system\b",
    r"\bguest os\b",
]


# Provider-side infrastructure topics.
AWS_DOMAIN_PATTERNS = [
    r"\bphysical\b",
    r"\bdata cent(?:er|re)s?\b",
    r"\binfrastructure\b",
    r"\bhardware\b",
    r"\bphysical servers?\b",
    r"\bservers?\b",
    r"\bcloud platform\b",
    r"\bvirtualization\b",
    r"\bhost operating system\b",
    r"\bhost infrastructure\b",
    r"\bphysical network\b",
    r"\bphysical facilities\b",
    r"\bfacilities\b",
    r"\bbuildings\b",
    r"\bhardware layer\b",
    r"\bserver fleet\b",
    r"\bunderlying hardware\b",
    r"\bpower and cooling\b",
]


RESPONSIBILITY_PATTERNS = [
    r"\bwho\b",
    r"\bwhich party\b",
    r"\bwhich side\b",
    r"\bwhich organization\b",
    r"\bwho is responsible\b",
    r"\bwho is accountable\b",
    r"\bwho is in charge\b",
    r"\bwhat .* responsibilities\b",
    r"\bwhat .* responsibility\b",
    r"\bwhat .* obligations\b",
    r"\bwhat .* duties\b",
    r"\bwhich .* tasks\b",
    r"\btasks? belong to\b",
    r"\bdut(?:y|ies) belong to\b",
    r"\bmust .* (?:do|perform|configure|secure|manage|maintain|protect)\b",
    r"\bshould .* (?:do|perform|configure|secure|manage|maintain|protect)\b",
    r"\bexpected to\b",
    r"\bneed to\b",
    r"\baccountable for\b",
    r"\bresponsible for\b",
    r"\bhandled by\b",
    r"\bbelongs to\b",
]


ACTOR_ACTION_PATTERNS = [
    r"\bwhat does aws\b",
    r"\bwhat does the provider\b",
    r"\bwhat does the cloud provider\b",
    r"\bwhat .* does the provider\b",
    r"\bwhat .* does aws\b",
]


COMPARISON_PATTERNS = [
    r"\bcompare\b",
    r"\bdifference between\b",
    r"\bversus\b",
    r"\bvs\b",
    r"\bboth\b",
]


# Only treat an organization as the customer when the wording
# explicitly indicates self-management or ownership.
ORGANIZATION_SELF_MANAGEMENT_PATTERNS = [
    r"\borganizations? (?:must|should|need to) .* \bthemselves\b",
    r"\borganizations? .* \btheir own\b",
    r"\bthe organization\b.*\bits own\b",
    r"\bthe organization\b.*\bits virtual machines\b",
    r"\bthe organization\b.*\bits applications\b",
    r"\bmust organizations configure themselves\b",
]


def normalize_query(query):
    query = unicodedata.normalize("NFKC", str(query).lower())
    query = query.replace("’", "'")
    query = re.sub(r"[^a-z0-9\s']", " ", query)
    query = re.sub(r"\s+", " ", query)
    return query.strip()


def matches_any(text, patterns):
    return any(re.search(pattern, text) for pattern in patterns)


def has_responsibility_intent(text):
    return (
        matches_any(text, RESPONSIBILITY_PATTERNS)
        or matches_any(text, ACTOR_ACTION_PATTERNS)
    )


def classify_scope(query):
    text = normalize_query(query)

    if not text:
        return "GENERAL"

    if matches_any(text, COMPARISON_PATTERNS):
        return "GENERAL"

    if not has_responsibility_intent(text):
        return "GENERAL"

    customer_party = (
        matches_any(text, CUSTOMER_PARTY_PATTERNS)
        or matches_any(text, ORGANIZATION_SELF_MANAGEMENT_PATTERNS)
    )

    aws_party = matches_any(text, AWS_PARTY_PATTERNS)

    customer_domain = matches_any(text, CUSTOMER_DOMAIN_PATTERNS)
    aws_domain = matches_any(text, AWS_DOMAIN_PATTERNS)

    # Conflicting explicit party references are ambiguous.
    if customer_party and aws_party:
        return "GENERAL"

    # Conflicting technical domains are ambiguous.
    if customer_domain and aws_domain:
        return "GENERAL"

    # Explicit party references take priority.
    if customer_party:
        return "CUSTOMER_RESPONSIBILITIES"

    if aws_party:
        return "AWS_RESPONSIBILITIES"

    if customer_domain:
        return "CUSTOMER_RESPONSIBILITIES"

    if aws_domain:
        return "AWS_RESPONSIBILITIES"

    return "GENERAL"


def main():
    confusion = {
        actual: {predicted: 0 for predicted in LABELS}
        for actual in LABELS
    }

    errors = []

    print("=" * 85)
    print("RESPONSIBILITY SCOPE CLASSIFIER V5")
    print("=" * 85)

    for query, expected in TEST_CASES:
        predicted = classify_scope(query)
        confusion[expected][predicted] += 1

        passed = predicted == expected

        print(f"\n{'PASS' if passed else 'FAIL'}")
        print(f"Query: {query}")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")

        if not passed:
            errors.append({
                "query": query,
                "expected": expected,
                "predicted": predicted,
            })

    total = len(TEST_CASES)
    correct = sum(confusion[label][label] for label in LABELS)

    print("\n" + "=" * 85)
    print("CONFUSION MATRIX")
    print("=" * 85)

    print(
        f"{'ACTUAL / PREDICTED':32}"
        f"{'CUSTOMER':15}"
        f"{'AWS':15}"
        f"{'GENERAL':15}"
    )

    for actual in LABELS:
        print(
            f"{actual:32}"
            f"{confusion[actual]['CUSTOMER_RESPONSIBILITIES']:<15}"
            f"{confusion[actual]['AWS_RESPONSIBILITIES']:<15}"
            f"{confusion[actual]['GENERAL']:<15}"
        )

    print("\n" + "=" * 85)
    print("FINAL METRICS")
    print("=" * 85)

    print(f"Total examples: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {len(errors)}")
    print(f"Accuracy: {correct / total:.2%}")

    print("\nCLASS-WISE METRICS")

    for label in LABELS:
        tp = confusion[label][label]

        fp = sum(
            confusion[other][label]
            for other in LABELS if other != label
        )

        fn = sum(
            confusion[label][other]
            for other in LABELS if other != label
        )

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        print(f"\n{label}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall: {recall:.2%}")
        print(f"F1: {f1:.2%}")

    if errors:
        print("\n" + "=" * 85)
        print("MISCLASSIFIED QUERIES")
        print("=" * 85)

        for error in errors:
            print(f"\nQuery: {error['query']}")
            print(f"Expected: {error['expected']}")
            print(f"Predicted: {error['predicted']}")

    print("\nEXPERIMENT COMPLETED")
    print(
        "Development-set performance does not establish "
        "generalization to unseen questions or documents."
    )


if __name__ == "__main__":
    main()
