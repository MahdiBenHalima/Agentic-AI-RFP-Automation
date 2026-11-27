
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from defusedxml import ElementTree as ET

from schemas.eforms import (
    EFormsLot,
    EFormsNotice,
    NoticeType,
)


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def direct_child(element, name: str):
    for child in element:
        if local_name(child.tag) == name:
            return child
    return None


def child_text(element, name: str):
    if element is None:
        return None

    child = direct_child(element, name)

    if child is None:
        return None

    return (child.text or "").strip() or None


def first_descendant_text(element, name: str):
    if element is None:
        return None

    for child in element.iter():
        if local_name(child.tag) == name:
            value = (child.text or "").strip()
            if value:
                return value

    return None


def descendants(element, name: str):
    if element is None:
        return []

    return [
        child
        for child in element.iter()
        if local_name(child.tag) == name
    ]


def parse_datetime_value(
    date_value: str | None,
    time_value: str | None = None,
):
    if not date_value:
        return None

    # Exemples :
    # 2026-11-11+01:00
    # 2026-12-07+00:00
    # 2026-12-07
    match = re.fullmatch(
        r"(\d{4}-\d{2}-\d{2})"
        r"(Z|[+-]\d{2}:\d{2})?",
        date_value,
    )

    if not match:
        return None

    date_part, date_offset = match.groups()

    if time_value:
        # Une heure peut déjà porter son offset.
        time_part = time_value.replace("Z", "+00:00")

        if re.search(
            r"(Z|[+-]\d{2}:\d{2})$",
            time_value,
        ):
            return datetime.fromisoformat(
                f"{date_part}T{time_part}"
            )

        if date_offset:
            offset = (
                "+00:00"
                if date_offset == "Z"
                else date_offset
            )
            return datetime.fromisoformat(
                f"{date_part}T{time_part}{offset}"
            )

        return datetime.fromisoformat(
            f"{date_part}T{time_part}"
        )

    offset = (
        "+00:00"
        if date_offset == "Z"
        else (date_offset or "")
    )

    return datetime.fromisoformat(
        f"{date_part}T00:00:00{offset}"
    )


def extract_cpv(element):
    codes = set()

    for classification in descendants(
        element,
        "MainCommodityClassification",
    ):
        code = first_descendant_text(
            classification,
            "ItemClassificationCode",
        )

        if code and re.fullmatch(r"\d{8}", code):
            codes.add(code)

    return sorted(codes)


def extract_urls(element):
    urls = set()

    for node in element.iter():
        if local_name(node.tag) not in {
            "URI",
            "DocumentURI",
        }:
            continue

        value = (node.text or "").strip()
        parsed = urlparse(value)

        if (
            parsed.scheme in {"http", "https"}
            and parsed.hostname
        ):
            urls.add(value)

    return sorted(urls)


def extract_deadline(lot_element):
    """
    Recherche une échéance dans TenderingProcess.

    Ce résultat reste à valider contre les
    chemins eForms réels et les attributs BT.
    """

    processes = descendants(
        lot_element,
        "TenderingProcess",
    )

    for process in processes:
        for period in descendants(
            process,
            "TenderSubmissionDeadlinePeriod",
        ):
            date_value = child_text(
                period,
                "EndDate",
            )
            time_value = child_text(
                period,
                "EndTime",
            )

            result = parse_datetime_value(
                date_value,
                time_value,
            )

            if result is not None:
                return result

    return None



def parse_eforms(
    path: str | Path,
    publication_number: str,
) -> EFormsNotice:

    root = ET.parse(path).getroot()
    root_name = local_name(root.tag)

    notice_type = {
        "ContractNotice": NoticeType.CONTRACT_NOTICE,
        "ContractAwardNotice": NoticeType.CONTRACT_AWARD,
    }.get(root_name, NoticeType.OTHER)

    publication_date = parse_datetime_value(
        first_descendant_text(
            root,
            "PublicationDate",
        )
    )

    warnings = []
    lots = []
    seen_lot_ids = set()

    # Les lots réels eForms sont définis
    # dans ProcurementProjectLot, directement
    # sous ContractNotice ou ContractAwardNotice.
    #
    # TenderLot dans NoticeResult est une référence,
    # et ne doit pas être considéré comme
    # une définition indépendante du lot.

    for lot_element in root:

        if local_name(lot_element.tag) != "ProcurementProjectLot":
            continue

        lot_id = child_text(
            lot_element,
            "ID",
        )

        if not lot_id:
            warnings.append(
                "ProcurementProjectLot sans identifiant"
            )
            continue

        if lot_id in seen_lot_ids:
            warnings.append(
                f"Lot dupliqué ignoré : {lot_id}"
            )
            continue

        seen_lot_ids.add(lot_id)

        project = direct_child(
            lot_element,
            "ProcurementProject",
        )

        lot = EFormsLot(
            lot_id=lot_id,
            title=first_descendant_text(
                project,
                "Name",
            ),
            description=first_descendant_text(
                project,
                "Description",
            ),
            cpv_codes=extract_cpv(
                project
                if project is not None
                else lot_element
            ),
            submission_deadline=extract_deadline(
                lot_element
            ),
            document_urls=extract_urls(
                lot_element
            ),
        )

        lots.append(lot)

    if not lots:
        warnings.append(
            "Aucun ProcurementProjectLot exploitable trouvé."
        )

    return EFormsNotice(
        publication_number=publication_number,
        notice_type=notice_type,
        publication_date=publication_date,
        lots=lots,
        document_urls=extract_urls(root),
        warnings=warnings,
    )
