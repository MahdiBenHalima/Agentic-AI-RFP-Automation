
from pydantic import BaseModel, Field


class TenderDocument(BaseModel):
    publication_number: str
    source: str = "TED"

    document_url: str
    local_path: str
    sha256: str

    document_type: str = "NOTICE_XML"
    format: str = "XML"

    title: str | None = None
    extracted_text: str = ""

    cpv_codes: list[str] = Field(
        default_factory=list
    )

    dates_found: list[str] = Field(
        default_factory=list
    )

    lot_ids: list[str] = Field(
        default_factory=list
    )

    extraction_warnings: list[str] = Field(
        default_factory=list
    )
