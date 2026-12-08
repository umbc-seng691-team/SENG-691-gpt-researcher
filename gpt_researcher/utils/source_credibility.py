"Switch to manual approach rather than using LLM"
from urllib.parse import urlparse
from collections import Counter
import logging
import math
import re

logger = logging.getLogger(__name__)

# domains considered institutionally or editorially credible - as credited by harvard?spelling standards
TRUSTED_DOMAINS = {
    "reuters.com",
    "apnews.com",
    "pbs.org",
    "bbc.com",
    "bbc.co.uk",
    "nature.com",
    "science.org",
    "sciencedirect.com",
    "britannica.com",
    "pewresearch.org",
    "who.int",
    "cdc.gov",
    "nih.gov",
    "ieee.org",
    "acm.org",
}


def match_domain(domain, trusted):
    return domain == trusted or domain.endswith("." + trusted)


def fetch_domain(url):
    try:
        return urlparse(url).hostname.lower().removeprefix("www.") or ""
    except (ValueError, AttributeError):
        return ""


def _source_text(value):
    return value if isinstance(value, str) else ""


def evaluate_source(source):
    url = _source_text(source.get("url"))
    title = _source_text(source.get("title"))
    content = _source_text(source.get("content")) or _source_text(source.get("raw_content"))

    domain = fetch_domain(url)
    text_content = (title + " " + content).lower()

    score = 0
    response = []

    # domain credibility - certain domains can only be created by specfic institutional organizations...
    if any(match_domain(domain, d) for d in TRUSTED_DOMAINS):
        score += 30
        response.append("Established institutional or editorial domain")

    elif domain.endswith((".gov", ".gov.uk", ".int")):
        score += 30
        response.append("Government or international organization domain")

    elif domain.endswith((".edu", ".ac.uk")):
        score += 27
        response.append("Academic domain")

    elif domain.endswith(".org"):
        score += 18
        response.append("Organization domain")

    elif domain.endswith(".com"):
        score += 12
        response.append("Commercial domain")

    else:
        score += 8
        response.append("Unclassified domain")

    # connection security - https have better traffic control, and verification of network responses 
    if url.lower().startswith("https://"):
        score += 5
        response.append("Uses HTTPS")
    else:
        response.append("Does not use HTTPS")

    #  evidence and references for things such as citations, bibliographies, doi...
    reference_patterns = [
        r"\breferences\b",
        r"\bbibliography\b",
        r"\bworks cited\b",
        r"\bdoi:\s*10\.",
        r"https?://doi\.org/10\.",
        r"\bcited\s+by\b",
        r"\bsource:\s",
    ]

    reference_matches = sum(
        1 for pattern in reference_patterns
        if re.search(pattern, text_content)
    )

    research_score = min(reference_matches * 5, 25) # can't let reference score go above
    score += research_score

    if research_score:
        response.append("Supporting reference indication found")
    else:
        response.append("Few supporting reference found")

    # author transparency 
    author = source.get("author")

    if author:
        score += 15
        response.append("Author information provided")
    elif re.search(r"\bby\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?", title + " " + content):
        score += 10
        response.append("Possible author information found")
    else:
        response.append("Author information not identified")

    # publisher transparency 
    publisher = source.get("publisher")

    organization_signals = [
        "about us",
        "our mission",
        "contact us",
        "about the author",
    ]

    if publisher or any(
        signal in text_content for signal in organization_signals
    ):
        score += 15
        response.append("Publisher information indication found")
    else:
        response.append("Publisher information not identified")

    # publication transparency 
    publication_date = (
        source.get("published_date")
        or source.get("publication_date")
        or source.get("date")
    )

    if publication_date:
        score += 10
        response.append("Publication date available")
    else:
        response.append("Publication date not identified")

    score = min(score, 100)

    # credibility classification - scoring standard for how credible source is
    if score >= 80:
        label = "High credibility"
    elif score >= 60:
        label = "Decent credibility"
    elif score >= 40:
        label = "Limited credibility"
    else:
        label = "Low credibility"

    return {
        "credibility_score": score,
        "credibility_label": label,
        "credibility_reasons": response,
        "credibility_domain": domain,
    }


def prioritize_sources(sources):
    evaluated_sources = []

    logger.info(
        f"Credibility evaluation for {len(sources)} sources..."
    )

    for source in sources:
        credibility = evaluate_source(source)

        source.update(credibility)

        source["needs_verification"] = (
            source["credibility_score"] < 28 
        )

        evaluated_sources.append(source)

        logger.info(
            f"Source: {source.get('title', 'Untitled')} | "
            f"Score: {source['credibility_score']} | "
            f"Label: {source['credibility_label']} | "
            f"Needs verification: {source['needs_verification']}"
        )

    # prioritize higher credibility scores
    evaluated_sources.sort(
        key=lambda source: source["credibility_score"],
        reverse=True
    )

    logger.info("Sources after credibility prioritization| ")

    for index, source in enumerate(evaluated_sources, start=1):
        logger.info(
            f"{index}. {source.get('title', 'Untitled')} "
            f"Credibility Score: ({source['credibility_score']}/100)"
        )

    return evaluated_sources
