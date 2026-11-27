
from enum import Enum

from pydantic import BaseModel, Field

from schemas.tender import Tender
from preprocessing.deduplication import normalize_text


class TriageDecision(str, Enum):
    CANDIDATE = "CANDIDATE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class TriageResult(BaseModel):
    rfp_id: str
    decision: TriageDecision
    matched_keywords: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


TECH_KEYWORDS = {
    "software development",
    "it services",
    "computer services",
    "cybersecurity",
    "ethical hacking",
    "information security",
    "machine learning",
    "artificial intelligence",
    "cloud computing",
    "data analytics",
    "digital platform",
    "software",
    "informatique",
    "developpement logiciel",
    "cybersecurite",
}

EXCLUSION_PATTERNS = {
    "office and computing machinery",
    "except furniture and software packages",
    "pharmaceutical products",
    "highway maintenance",
    "civil engineering work",
    "electrical supplies",
    "insurance services",
}


def triage_ted_notice(tender: Tender) -> TriageResult:
    text = normalize_text(
        " ".join([
            tender.title or "",
            tender.description or "",
        ])
    )

    exclusions = sorted(
        pattern
        for pattern in EXCLUSION_PATTERNS
        if normalize_text(pattern) in text
    )

    if exclusions:
        return TriageResult(
            rfp_id=tender.rfp_id,
            decision=TriageDecision.OUT_OF_SCOPE,
            reasons=["EXCLUSION_PATTERN_MATCHED"],
            matched_keywords=exclusions,
        )


    matches = sorted(
        keyword
        for keyword in TECH_KEYWORDS
        if normalize_text(keyword) in text
    )

    if matches:
        return TriageResult(
            rfp_id=tender.rfp_id,
            decision=TriageDecision.CANDIDATE,
            matched_keywords=matches,
            reasons=["TECHNICAL_RELEVANCE_DETECTED"],
        )

    if not text:
        return TriageResult(
            rfp_id=tender.rfp_id,
            decision=TriageDecision.NEEDS_REVIEW,
            reasons=["INSUFFICIENT_METADATA"],
        )

    return TriageResult(
        rfp_id=tender.rfp_id,
        decision=TriageDecision.OUT_OF_SCOPE,
        reasons=["NO_TECHNICAL_SIGNAL_IN_METADATA"],
    )
