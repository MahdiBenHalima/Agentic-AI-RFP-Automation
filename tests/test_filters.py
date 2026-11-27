
from datetime import date

from schemas.tender import Tender
from preprocessing.filters import (
    evaluate_tender,
    FilterDecision
)
from preprocessing.filter_config import FilterConfig


TODAY = date(2026, 11, 11)


def make_tender(**overrides):
    data = {
        "rfp_id": "TEST-001",
        "title": "AI Network Monitoring Platform",
        "country": "Tunisia",
        "deadline": date(2026, 12, 15),
        "budget": 300000,
        "description": "Machine learning platform"
    }

    data.update(overrides)
    return Tender(**data)


def test_valid_tender():
    result = evaluate_tender(
        make_tender(),
        FilterConfig(),
        TODAY
    )

    assert result.decision == FilterDecision.ACCEPTED


def test_expired_deadline():
    result = evaluate_tender(
        make_tender(deadline=date(2026, 10, 30)),
        FilterConfig(),
        TODAY
    )

    assert "EXPIRED_DEADLINE" in result.reasons


def test_deadline_too_close():
    result = evaluate_tender(
        make_tender(deadline=date(2026, 11, 12)),
        FilterConfig(),
        TODAY
    )

    assert "DEADLINE_TOO_CLOSE" in result.reasons


def test_country_not_allowed():
    result = evaluate_tender(
        make_tender(country="Brazil"),
        FilterConfig(),
        TODAY
    )

    assert "COUNTRY_NOT_ALLOWED" in result.reasons


def test_budget_too_low():
    config = FilterConfig(min_budget=500000)

    result = evaluate_tender(
        make_tender(budget=100000),
        config,
        TODAY
    )

    assert "BUDGET_TOO_LOW" in result.reasons


def test_no_relevant_keywords():
    result = evaluate_tender(
        make_tender(
            title="Construction of a Highway",
            description="Road construction project"
        ),
        FilterConfig(),
        TODAY
    )

    assert "NO_RELEVANT_KEYWORDS" in result.reasons
