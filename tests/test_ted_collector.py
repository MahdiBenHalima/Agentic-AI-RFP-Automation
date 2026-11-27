
from datetime import date

import pytest

from collectors.ted_collector import TEDCollector
from collectors.ted_mapper import (
    extract_text,
    map_ted_notice
)


def test_multilingual_title():
    value = {
        "fra": "Plateforme numérique",
        "eng": "Digital Platform"
    }

    assert extract_text(value) == "Digital Platform"


def test_ted_notice_mapping():
    notice = {
        "publication-number": "123456-2026",
        "publication-date": "2026-11-10",
        "notice-title": {
            "eng": "AI Monitoring Platform"
        },
        "buyer-name": {
            "eng": "Example Telecom"
        },
        "buyer-country": "FRA"
    }

    tender = map_ted_notice(notice)

    assert tender.rfp_id == "TED-123456-2026"
    assert tender.title == "AI Monitoring Platform"
    assert tender.organization == "Example Telecom"
    assert tender.country == "France"
    assert tender.publication_date == date(2026, 11, 10)
    assert tender.deadline is None


def test_missing_publication_number():
    with pytest.raises(ValueError):
        map_ted_notice({
            "notice-title": "Example"
        })


def test_invalid_page_size():
    collector = TEDCollector()

    with pytest.raises(ValueError):
        collector.search(
            query="publication-date>=20261101",
            limit=300
        )


def test_collect_pagination(monkeypatch):
    collector = TEDCollector()

    pages = {
        1: {
            "notices": [
                {"publication-number": "A"},
                {"publication-number": "B"}
            ]
        },
        2: {
            "notices": [
                {"publication-number": "B"},
                {"publication-number": "C"}
            ]
        },
        3: {"notices": []}
    }

    def fake_search(query, limit, page):
        return pages[page]

    monkeypatch.setattr(
        collector,
        "search",
        fake_search
    )

    result = collector.collect(
        query="test",
        max_pages=3,
        page_size=2
    )

    assert len(result) == 3
    assert [
        item["publication-number"]
        for item in result
    ] == ["A", "B", "C"]
