
from datetime import datetime, timezone
from pydantic import BaseModel, Field


class DocumentBlock(BaseModel):
    block_id: str
    page_number: int = Field(ge=1)
    text: str
    bbox: tuple[float, float, float, float] | None = None


class DocumentPage(BaseModel):
    page_number: int = Field(ge=1)
    text: str
    blocks: list[DocumentBlock] = Field(default_factory=list)
    character_count: int = 0
    needs_ocr: bool = False


class ProcessedDocument(BaseModel):
    document_id: str
    publication_number: str
    lot_ids: list[str] = Field(default_factory=list)

    filename: str
    source_path: str
    source_url: str | None = None

    sha256: str
    page_count: int
    pages: list[DocumentPage]

    total_characters: int
    pages_needing_ocr: list[int] = Field(default_factory=list)

    processed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
