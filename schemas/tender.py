
from datetime import date, datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, ConfigDict


class TenderStatus(str, Enum):
    NEW = "NEW"
    QUALIFIED = "QUALIFIED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    ANALYZED = "ANALYZED"


class TenderRequirement(BaseModel):
    category: str
    description: str
    importance: str = "MEDIUM"


class Tender(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    rfp_id: str
    title: str
    organization: str | None = None
    prospect: str | None = None
    sector: str | None = None
    country: str | None = None

    publication_date: date | None = None
    deadline: date | None = None

    budget: float | None = Field(
        default=None,
        ge=0
    )
    currency: str | None = None

    description: str = ""
    requirements: list[TenderRequirement] = Field(
        default_factory=list
    )

    source: str = "local"
    source_url: str | None = None
    source_file: str | None = None

    raw_text: str = ""

    status: TenderStatus = TenderStatus.NEW

    collected_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def is_expired(self) -> bool:
        return (
            self.deadline is not None
            and self.deadline < datetime.now(timezone.utc).date()
        )
