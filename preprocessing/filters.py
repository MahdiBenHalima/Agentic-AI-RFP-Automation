
import re
import unicodedata

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field

from schemas.tender import Tender
from preprocessing.filter_config import FilterConfig


class FilterDecision(str, Enum):
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"


class FilterResult(BaseModel):
    rfp_id: str
    decision: FilterDecision
    reasons: list[str] = Field(default_factory=list)
    matched_keywords: list[str] = Field(default_factory=list)


def normalize(value: str | None) -> str:
    text = unicodedata.normalize("NFKD", value or "")
    text = "".join(
        c for c in text
        if not unicodedata.combining(c)
    )
    return re.sub(r"\s+", " ", text.casefold()).strip()


def evaluate_tender(
    tender: Tender,
    config: FilterConfig,
    today: date | None = None
) -> FilterResult:

    today = today or date.today()
    reasons = []

    # 1. Pays
    if config.allowed_countries and tender.country:
        if normalize(tender.country) not in {
            normalize(c) for c in config.allowed_countries
        }:
            reasons.append("COUNTRY_NOT_ALLOWED")

    # 2. Deadline
    if tender.deadline is None:
        if config.reject_missing_deadline:
            reasons.append("MISSING_DEADLINE")
    else:
        remaining_days = (tender.deadline - today).days

        if config.reject_expired and remaining_days < 0:
            reasons.append("EXPIRED_DEADLINE")
        elif remaining_days >= 0 and (
            remaining_days < config.min_days_before_deadline
        ):
            reasons.append("DEADLINE_TOO_CLOSE")

    # 3. Budget
    if (
        config.min_budget is not None
        and tender.budget is not None
        and tender.budget < config.min_budget
    ):
        reasons.append("BUDGET_TOO_LOW")

    # 4. Pertinence technique
    content = normalize(
        " ".join([
            tender.title,
            tender.description,
            " ".join(
                req.description
                for req in tender.requirements
            )
        ])
    )

    matched_keywords = sorted([
        keyword
        for keyword in config.relevant_keywords
        if normalize(keyword) in content
    ])

    if (
        config.require_relevant_keyword
        and not matched_keywords
    ):
        reasons.append("NO_RELEVANT_KEYWORDS")

    # 5. CPV
    # Le schéma Tender actuel ne possède pas encore
    # de champ CPV : ce contrôle sera ajouté lors
    # de l'intégration des sources officielles.

    decision = (
        FilterDecision.REJECTED
        if reasons
        else FilterDecision.ACCEPTED
    )

    return FilterResult(
        rfp_id=tender.rfp_id,
        decision=decision,
        reasons=reasons,
        matched_keywords=matched_keywords
    )


def filter_tenders(
    tenders: list[Tender],
    config: FilterConfig | None = None,
    today: date | None = None
) -> tuple[list[Tender], list[FilterResult]]:

    config = config or FilterConfig()

    selected = []
    results = []

    for tender in tenders:
        result = evaluate_tender(
            tender,
            config,
            today=today
        )

        results.append(result)

        if result.decision == FilterDecision.ACCEPTED:
            selected.append(tender)

    return selected, results
