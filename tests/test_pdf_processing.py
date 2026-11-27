
import pymupdf as fitz
import pytest

from document_processing.pdf_parser import PDFDocumentParser
from document_processing.document_quality import evaluate_document_quality
from document_processing.pdf_parser import (
    PDFDocumentParser,
)
from document_processing.document_quality import (
    evaluate_document_quality,
)


def create_test_pdf(path, text="Example procurement document"):
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), text)
    pdf.save(path)
    pdf.close()


def test_pdf_text_extraction(tmp_path):
    path = tmp_path / "test.pdf"
    create_test_pdf(path)

    parser = PDFDocumentParser(
        min_page_characters=5
    )

    document = parser.parse(
        path,
        publication_number="123456-2026",
        lot_ids=["LOT-0001"],
    )

    assert document.page_count == 1
    assert "Example procurement document" in document.pages[0].text
    assert document.lot_ids == ["LOT-0001"]
    assert len(document.sha256) == 64


def test_pdf_page_provenance(tmp_path):
    path = tmp_path / "test.pdf"
    create_test_pdf(path)

    document = PDFDocumentParser().parse(
        path,
        publication_number="123456-2026",
    )

    assert document.pages[0].page_number == 1
    assert document.pages[0].blocks
    assert document.pages[0].blocks[0].bbox is not None


def test_empty_pdf_quality(tmp_path):
    path = tmp_path / "empty.pdf"

    pdf = fitz.open()
    pdf.new_page()
    pdf.save(path)
    pdf.close()

    document = PDFDocumentParser().parse(
        path,
        publication_number="123456-2026",
    )

    quality = evaluate_document_quality(
        document
    )

    assert quality.extraction_status == "NO_TEXT"
    assert quality.ocr_candidate_pages == [1]


def test_missing_pdf():
    parser = PDFDocumentParser()

    with pytest.raises(FileNotFoundError):
        parser.parse(
            "missing_file.pdf",
            publication_number="123456-2026",
        )
