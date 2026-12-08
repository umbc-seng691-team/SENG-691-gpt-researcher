
import pytest

from gpt_researcher.utils.source_credibility import (
    match_domain,
    fetch_domain,
    evaluate_source,
    prioritize_sources,
)


def test_match_domain():
    assert match_domain("reuters.com", "reuters.com")
    assert match_domain("www.reuters.com", "reuters.com")
    assert match_domain("news.reuters.com", "reuters.com")
    assert not match_domain("fake-reuters.com", "reuters.com")


def test_fetch_domain():
    assert fetch_domain("https://www.reuters.com/article") == "reuters.com"
    assert fetch_domain("http://news.bbc.com:8080/article") == "news.bbc.com"
    assert fetch_domain("") == ""


@pytest.mark.parametrize("field", ["url", "title", "content", "raw_content"])
@pytest.mark.parametrize("value", [None, 123])
def test_score_treats_non_text_fields_as_missing(field, value):
    source = {"url": "https://example.org", "title": "Research Article"}
    source.pop(field, None)

    assert evaluate_source({**source, field: value}) == evaluate_source(source)


def test_score_uses_raw_content_when_content_is_null():
    result = evaluate_source({"content": None, "raw_content": "References are provided."})

    assert "Supporting reference indication found" in result["credibility_reasons"]


def test_trusted_domain_score():
    source = {
        "url": "https://www.reuters.com/article",
        "title": "Research Findings",
        "content": "",
    }

    result = evaluate_source(source)

    assert result["credibility_score"] == 35
    assert result["credibility_domain"] == "reuters.com"


def test_academic_domain_score():
    source = {
        "url": "https://university.edu/research",
        "title": "Research Article",
        "content": "",
    }

    result = evaluate_source(source)

    assert result["credibility_score"] == 32
    assert result["credibility_domain"] == "university.edu"


def test_https_adds_points():
    https_source = {
        "url": "https://example.com",
        "title": "Example",
        "content": "",
    }

    http_source = {
        "url": "http://example.com",
        "title": "Example",
        "content": "",
    }

    https_result = evaluate_source(https_source)
    http_result = evaluate_source(http_source)

    assert https_result["credibility_score"] == (
        http_result["credibility_score"] + 5
    )


def test_reference_indicators_add_points():
    source = {
        "url": "https://example.com",
        "title": "Research Article",
        "content": "References and bibliography are provided.",
    }

    result = evaluate_source(source)

    assert "Supporting reference indication found" in (
        result["credibility_reasons"]
    )
    assert result["credibility_score"] == 27


def test_reference_score_is_capped():
    source = {
        "url": "https://example.com",
        "title": "Research Article",
        "content": (
            "References bibliography works cited "
            "doi: 10.1234/example cited by source: research"
        ),
    }

    result = evaluate_source(source)

    assert result["credibility_score"] == 42


def test_author_transparency():
    source = {
        "url": "https://example.com",
        "title": "Research Article",
        "content": "",
        "author": "John Smith",
    }

    result = evaluate_source(source)

    assert "Author information provided" in result["credibility_reasons"]
    assert result["credibility_score"] == 32


def test_publisher_transparency():
    source = {
        "url": "https://example.com",
        "title": "Research Article",
        "content": "",
        "publisher": "Example Publisher",
    }

    result = evaluate_source(source)

    assert "Publisher information indication found" in (
        result["credibility_reasons"]
    )
    assert result["credibility_score"] == 32


def test_publication_date():
    source = {
        "url": "https://example.com",
        "title": "Research Article",
        "content": "",
        "published_date": "2026-01-01",
    }

    result = evaluate_source(source)

    assert "Publication date available" in result["credibility_reasons"]
    assert result["credibility_score"] == 27


@pytest.mark.parametrize(
    "source, expected_label",
    [
        (
            {
                "url": "http://example.net",
                "title": "Example",
                "content": "",
            },
            "Low credibility",
        ),
        (
            {
                "url": "https://example.com",
                "title": "Example",
                "content": "",
                "author": "Jane Smith",
                "publisher": "Example Publisher",
            },
            "Limited credibility",
        ),
        (
            {
                "url": "https://something.com",
                "title": "something",
                "content": (
                    "References bibliography works cited "
                    "DOI: 10.1234/something "
                    "https://doi.org/10.1234/something "
                    "cited by source:"
                ),
                "author": "Amanda Begins",
                "publisher": "Something Publisher",
            },
            "Decent credibility",
        ),
        (
            {
                "url": "https://www.cdc.gov",
                "title": "Whatever",
                "content": (
                    "References bibliography works cited "
                    "DOI: 10.1234/example "
                    "https://doi.org/10.1234/whatever "
                    "cited by source:"
                ),
                "author": "Davis Diola",
                "publisher": "CDC",
                "published_date": "2026-01-01",
            },
            "High credibility",
        ),
    ],
)
def test_credibility_labels(source, expected_label):
    result = evaluate_source(source)

    assert result["credibility_label"] == expected_label


def test_prioritize_sources_sorts_by_score():
    sources = [
        {
            "url": "https://unknown-domain.net",
            "title": "Unknown Source",
            "content": "",
        },
        {
            "url": "https://www.reuters.com",
            "title": "Reuters Article",
            "content": "",
            "author": "John Smith",
            "publisher": "Reuters",
            "published_date": "2026-01-01",
        },
    ]

    result = prioritize_sources(sources)

    assert len(result) == 2
    assert (
        result[0]["credibility_score"]
        >= result[1]["credibility_score"]
    )
    assert result[0]["title"] == "Reuters Article"


def test_prioritize_sources_adds_verification_flag():
    sources = [
        {
            "url": "https://unknown-domain.net",
            "title": "Unknown Source",
            "content": "",
        }
    ]

    result = prioritize_sources(sources)

    assert "needs_verification" in result[0]
    assert result[0]["needs_verification"] is True


def test_prioritize_sources_preserves_source_data():
    sources = [
        {
            "url": "https://example.com",
            "title": "Example Article",
            "content": "Example content",
            "custom_field": "preserve this",
        }
    ]

    result = prioritize_sources(sources)

    assert result[0]["custom_field"] == "preserve this"
    assert result[0]["title"] == "Example Article"
    assert "credibility_score" in result[0]
