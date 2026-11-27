
import re
from pathlib import Path

from defusedxml import ElementTree as ET

from schemas.tender_document import TenderDocument


def local_name(tag: str) -> str:
    return tag.split("}")[-1].split(":")[-1]


def parse_ted_xml(
    path: str | Path,
    publication_number: str,
    document_url: str,
    sha256: str,
) -> TenderDocument:

    path = Path(path)
    root = ET.parse(path).getroot()

    texts = []
    cpv_codes = set()
    dates_found = set()
    lot_ids = set()

    for element in root.iter():
        name = local_name(element.tag)
        value = (element.text or "").strip()

        if not value:
            continue

        texts.append(value)

        if name == "ItemClassificationCode":
            if re.fullmatch(r"\d{8}", value):
                cpv_codes.add(value)

        if name in {
            "ID",
            "LotID",
        } and re.fullmatch(
            r"LOT-\d+",
            value
        ):
            lot_ids.add(value)

        if re.fullmatch(
            r"\d{4}-\d{2}-\d{2}",
            value
        ):
            dates_found.add(value)

    extracted_text = "\n".join(texts)

    warnings = [
        "Extraction générique : les dates ne sont "
        "pas encore associées à leur rôle métier."
    ]

    return TenderDocument(
        publication_number=publication_number,
        document_url=document_url,
        local_path=str(path),
        sha256=sha256,
        extracted_text=extracted_text,
        cpv_codes=sorted(cpv_codes),
        dates_found=sorted(dates_found),
        lot_ids=sorted(lot_ids),
        extraction_warnings=warnings,
    )
