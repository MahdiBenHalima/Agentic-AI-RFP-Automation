
from schemas.tender import Tender
from preprocessing.deduplication import (
    deduplicate_tenders
)


def make_tender(
    rfp_id: str,
    title: str,
    organization: str,
    raw_text: str = ""
):
    return Tender(
        rfp_id=rfp_id,
        title=title,
        organization=organization,
        raw_text=raw_text,
        source="test"
    )


def test_exact_duplicate():
    a = make_tender(
        "RFP-001",
        "AI Network Monitoring",
        "Telecom A"
    )

    b = make_tender(
        "RFP-001",
        "AI Network Monitoring",
        "Telecom A"
    )

    unique, duplicates = deduplicate_tenders([a, b])

    assert len(unique) == 1
    assert len(duplicates) == 1


def test_fuzzy_duplicate():
    a = make_tender(
        "RFP-001",
        "AI Network Monitoring Platform",
        "Telecom Company A"
    )

    b = make_tender(
        "RFP-009",
        "AI Network Monitoring Platforms",
        "Telecom Company A"
    )

    unique, duplicates = deduplicate_tenders([a, b])

    assert len(unique) == 1
    assert len(duplicates) == 1


def test_different_companies():
    a = make_tender(
        "RFP-001",
        "AI Network Monitoring Platform",
        "Telecom Company A"
    )

    b = make_tender(
        "RFP-002",
        "AI Network Monitoring Platform",
        "Telecom Company B"
    )

    unique, duplicates = deduplicate_tenders([a, b])

    assert len(unique) == 2
    assert len(duplicates) == 0


def test_empty_raw_text_not_duplicate():
    a = make_tender(
        "RFP-001",
        "AI Monitoring",
        "Telecom A"
    )

    b = make_tender(
        "RFP-002",
        "Fraud Detection",
        "Bank B"
    )

    unique, duplicates = deduplicate_tenders([a, b])

    assert len(unique) == 2
    assert len(duplicates) == 0
