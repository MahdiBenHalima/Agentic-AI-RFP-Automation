
from enum import Enum

from pydantic import BaseModel, Field

from schemas.eforms import (
    EFormsNotice,
    NoticeType,
)


class OpportunityDecision(str, Enum):
    POTENTIAL_OPPORTUNITY = "POTENTIAL_OPPORTUNITY"
    NOT_AN_OPPORTUNITY = "NOT_AN_OPPORTUNITY"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class OpportunityResult(BaseModel):
    publication_number: str
    decision: OpportunityDecision
    reasons: list[str] = Field(
        default_factory=list
    )


def evaluate_opportunity(
    notice: EFormsNotice,
) -> OpportunityResult:

    if notice.notice_type == NoticeType.CONTRACT_AWARD:
        return OpportunityResult(
            publication_number=notice.publication_number,
            decision=OpportunityDecision.NOT_AN_OPPORTUNITY,
            reasons=["CONTRACT_AWARD_NOTICE"],
        )

    if notice.notice_type != NoticeType.CONTRACT_NOTICE:
        return OpportunityResult(
            publication_number=notice.publication_number,
            decision=OpportunityDecision.NEEDS_REVIEW,
            reasons=["UNKNOWN_NOTICE_TYPE"],
        )

    if not notice.lots:
        return OpportunityResult(
            publication_number=notice.publication_number,
            decision=OpportunityDecision.NEEDS_REVIEW,
            reasons=["NO_LOTS_EXTRACTED"],
        )

    return OpportunityResult(
        publication_number=notice.publication_number,
        decision=OpportunityDecision.POTENTIAL_OPPORTUNITY,
        reasons=["CONTRACT_NOTICE_WITH_LOTS"],
    )
