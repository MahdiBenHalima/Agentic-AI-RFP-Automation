
from dataclasses import dataclass

from schemas.document import ProcessedDocument


@dataclass
class DocumentQualityReport:
    document_id: str
    page_count: int
    total_characters: int
    average_characters_per_page: float
    ocr_candidate_pages: list[int]
    extraction_status: str


def evaluate_document_quality(
    document: ProcessedDocument,
) -> DocumentQualityReport:

    page_count = document.page_count

    average = (
        document.total_characters / page_count
        if page_count
        else 0.0
    )

    ocr_pages = document.pages_needing_ocr

    if document.total_characters == 0:
        status = "NO_TEXT"

    elif len(ocr_pages) == page_count:
        status = "LOW_TEXT"

    elif ocr_pages:
        status = "PARTIAL_TEXT"

    else:
        status = "TEXT_EXTRACTED"

    return DocumentQualityReport(
        document_id=document.document_id,
        page_count=page_count,
        total_characters=document.total_characters,
        average_characters_per_page=round(
            average, 2
        ),
        ocr_candidate_pages=ocr_pages,
        extraction_status=status,
    )
