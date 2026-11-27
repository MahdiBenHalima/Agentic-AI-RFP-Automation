
import hashlib
from pathlib import Path

import pymupdf as fitz

from schemas.document import (
    DocumentBlock,
    DocumentPage,
    ProcessedDocument,
)


class PDFDocumentParser:

    def __init__(
        self,
        min_page_characters: int = 50,
        max_pages: int = 1000,
        max_pdf_bytes: int = 100_000_000,
    ):
        self.min_page_characters = min_page_characters
        self.max_pages = max_pages
        self.max_pdf_bytes = max_pdf_bytes

    def parse(
        self,
        pdf_path: str | Path,
        publication_number: str,
        lot_ids: list[str] | None = None,
        source_url: str | None = None,
    ) -> ProcessedDocument:

        pdf_path = Path(pdf_path)

        if not pdf_path.is_file():
            raise FileNotFoundError(pdf_path)

        if pdf_path.stat().st_size > self.max_pdf_bytes:
            raise ValueError("PDF trop volumineux")

        sha256 = hashlib.sha256()

        with pdf_path.open("rb") as source:
            for chunk in iter(
                lambda: source.read(65536),
                b"",
            ):
                sha256.update(chunk)

        digest = sha256.hexdigest()
        document_id = (
            f"{publication_number}-{digest[:16]}"
        )

        pages = []
        total_characters = 0
        pages_needing_ocr = []

        with fitz.open(pdf_path) as pdf:

            if pdf.needs_pass:
                raise ValueError(
                    "PDF protégé par mot de passe"
                )

            if len(pdf) > self.max_pages:
                raise ValueError(
                    "Nombre de pages trop élevé"
                )

            for page_index, page in enumerate(pdf):
                page_number = page_index + 1

                raw_blocks = page.get_text(
                    "blocks",
                    sort=True,
                )

                blocks = []

                for block_index, block in enumerate(
                    raw_blocks
                ):
                    # PyMuPDF : bloc texte = type 0
                    if len(block) > 6 and block[6] != 0:
                        continue

                    text = str(block[4]).strip()

                    if not text:
                        continue

                    blocks.append(
                        DocumentBlock(
                            block_id=(
                                f"{document_id}-"
                                f"p{page_number}-"
                                f"b{block_index}"
                            ),
                            page_number=page_number,
                            text=text,
                            bbox=tuple(
                                float(value)
                                for value in block[:4]
                            ),
                        )
                    )

                page_text = "\n\n".join(
                    block.text for block in blocks
                )

                character_count = len(
                    page_text.strip()
                )

                # Heuristique : peu de texte extrait.
                # Cela ne prouve pas que la page
                # est scannée.
                needs_ocr = (
                    character_count
                    < self.min_page_characters
                )

                if needs_ocr:
                    pages_needing_ocr.append(
                        page_number
                    )

                total_characters += character_count

                pages.append(
                    DocumentPage(
                        page_number=page_number,
                        text=page_text,
                        blocks=blocks,
                        character_count=character_count,
                        needs_ocr=needs_ocr,
                    )
                )

        return ProcessedDocument(
            document_id=document_id,
            publication_number=publication_number,
            lot_ids=sorted(set(lot_ids or [])),
            filename=pdf_path.name,
            source_path=str(pdf_path.resolve()),
            source_url=source_url,
            sha256=digest,
            page_count=len(pages),
            pages=pages,
            total_characters=total_characters,
            pages_needing_ocr=pages_needing_ocr,
        )
