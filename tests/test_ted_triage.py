
from schemas.tender import Tender
from preprocessing.ted_triage import (
    triage_ted_notice,
    TriageDecision,
)
from collectors.ted_mapper import normalize_country


def test_country_normalization():
    assert normalize_country("AUT") == "Austria"
    assert normalize_country("PRT") == "Portugal"


def test_technical_notice():
    tender = Tender(
        rfp_id="TED-TEST-001",
        title="IT services and software development",
    )

    result = triage_ted_notice(tender)

    assert result.decision == TriageDecision.CANDIDATE


def test_non_technical_notice():
    tender = Tender(
        rfp_id="TED-TEST-002",
        title="Highway maintenance work",
    )

    result = triage_ted_notice(tender)

    assert result.decision == TriageDecision.OUT_OF_SCOPE


def test_office_equipment_false_positive():
    tender = Tender(
        rfp_id="TED-TEST-003",
        title=(
            "Office and computing machinery, "
            "equipment and supplies except "
            "furniture and software packages"
        ),
    )

    result = triage_ted_notice(tender)

    assert result.decision == TriageDecision.OUT_OF_SCOPE
