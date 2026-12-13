
import re
import unicodedata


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
    r"\bnetwork security (?:rules|policies|groups|controls?)\b",
    r"\bnetwork protections?\b",
    r"\bencryption\b",
    r"\bsecurity events?\b",
    r"\bsecurity incidents?\b",
    r"\bsuspicious activity\b",
    r"\blogin activity\b",
    r"\bcloud activity\b",
    r"\bactivity monitoring\b",
    r"\baccount access\b",
    r"\bsecurity controls?\b",
    r"\bcustomer managed\b",
    r"\bworkloads?\b",
    r"\bpatch(?:es|ing)?\b",
    r"\busers?\b",
    r"\bfirewalls?\b",
    r"\bsoftware\b",
    r"\binstalled software\b",
    r"\bdeployed software\b",
    r"\bsoftware vulnerabilities\b",
    r"\bvulnerabilit(?:y|ies)\b",
    r"\bguest operating system\b",
    r"\bguest os\b",
    r"\baccount login details\b",
    r"\blogin details\b",
]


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


EXTRA_INTENT_PATTERNS = [
    r"\bmust safeguard\b",
    r"\bmust take care of\b",
    r"\bresponsible for setting up\b",
    r"\bwhich party must\b",
    r"\bwho must\b",
]


BROAD_REQUEST_PATTERNS = [
    r"\blist all .* duties\b",
    r"\blist .* responsibilities\b",
    r"\blist all .* assigned to .* customers?\b",
    r"\ball .* responsibilities\b",
    r"\bevery .* responsibility\b",
    r"\bevery .* duties\b",
    r"\bwhat must .* take care of\b",
    r"\bwhat .* responsible for under shared responsibility\b",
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
    r"\bhow should .* be (?:protected|secured|managed|configured|monitored)\b",
    r"\bhow must .* be (?:protected|secured|managed|configured|monitored)\b",
    r"\bhow .* should .* be (?:protected|secured|managed|configured|monitored)\b",
    r"\bhow .* must .* be (?:protected|secured|managed|configured|monitored)\b",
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


ORGANIZATION_SELF_MANAGEMENT_PATTERNS = [
    r"\borganizations? (?:must|should|need to) .* \bthemselves\b",
    r"\borganizations? .* \btheir own\b",
    r"\bthe organization\b.*\bits own\b",
    r"\bthe organization\b.*\bits virtual machines\b",
    r"\bthe organization\b.*\bits applications\b",
    r"\bmust organizations configure themselves\b",
]


def normalize_query(query):
    """Normalize query text for classification."""

    query = unicodedata.normalize(
        "NFKC",
        str(query).lower()
    )

    query = query.replace("ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢", "'")
    query = re.sub(r"[^a-z0-9\s']", " ", query)
    query = re.sub(r"\s+", " ", query)

    return query.strip()


def matches_any(text, patterns):
    """Check whether any pattern matches the text."""

    return any(
        re.search(pattern, text)
        for pattern in patterns
    )


def has_responsibility_intent(text):
    """Detect whether the query asks about responsibility."""

    return (
        matches_any(text, RESPONSIBILITY_PATTERNS)
        or matches_any(text, ACTOR_ACTION_PATTERNS)
        or matches_any(text, EXTRA_INTENT_PATTERNS)
        or matches_any(text, BROAD_REQUEST_PATTERNS)
    )


def classify_scope(query):
    """
    Classify a query into one of three AWS responsibility scopes.

    Returns:
        CUSTOMER_RESPONSIBILITIES
        AWS_RESPONSIBILITIES
        GENERAL
    """

    text = normalize_query(query)

    if not text:
        return "GENERAL"

    # Keep comparisons and mixed responsibility questions general.
    if matches_any(text, COMPARISON_PATTERNS):
        return "GENERAL"

    if not has_responsibility_intent(text):
        return "GENERAL"

    customer_party = (
        matches_any(text, CUSTOMER_PARTY_PATTERNS)
        or matches_any(
            text,
            ORGANIZATION_SELF_MANAGEMENT_PATTERNS
        )
    )

    aws_party = matches_any(
        text,
        AWS_PARTY_PATTERNS
    )

    customer_domain = matches_any(
        text,
        CUSTOMER_DOMAIN_PATTERNS
    )

    aws_domain = matches_any(
        text,
        AWS_DOMAIN_PATTERNS
    )

    # Conflicting signals should not force a one-sided classification.
    if customer_party and aws_party:
        return "GENERAL"

    if customer_domain and aws_domain:
        return "GENERAL"

    if customer_party:
        return "CUSTOMER_RESPONSIBILITIES"

    if aws_party:
        return "AWS_RESPONSIBILITIES"

    if customer_domain:
        return "CUSTOMER_RESPONSIBILITIES"

    if aws_domain:
        return "AWS_RESPONSIBILITIES"

    return "GENERAL"


def reformulate_query(query):
    """
    Apply responsibility-aware reformulation only to
    customer-responsibility queries.
    """

    if classify_scope(query) == "CUSTOMER_RESPONSIBILITIES":
        return f"AWS customer responsibility {query.strip()}"

    return query.strip()
