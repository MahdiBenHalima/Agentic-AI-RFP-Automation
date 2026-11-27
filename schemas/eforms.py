
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class NoticeType(str, Enum):
    CONTRACT_NOTICE = "CONTRACT_NOTICE"
    CONTRACT_AWARD = "CONTRACT_AWARD"
    OTHER = "OTHER"


class EFormsLot(BaseModel):
    lot_id: str
    title: str | None = None
    description: str | None = None

    cpv_codes: list[str] = Field(
        default_factory=list
    )

    submission_deadline: datetime | None = None
    document_urls: list[str] = Field(
        default_factory=list
    )


class EFormsNotice(BaseModel):
    publication_number: str
    notice_type: NoticeType

    publication_date: datetime | None = None
    procedure_id: str | None = None

    lots: list[EFormsLot] = Field(
        default_factory=list
    )

    document_urls: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )
