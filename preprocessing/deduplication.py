
import hashlib
import re
import unicodedata

from rapidfuzz import fuzz

from schemas.tender import Tender


def normalize_text(value: str | None) -> str:
    value = unicodedata.normalize(
        "NFKD", value or ""
    )

    value = "".join(
        c for c in value
        if not unicodedata.combining(c)
    )

    value = value.casefold()
    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def content_hash(tender: Tender) -> str:
    text = normalize_text(tender.raw_text)

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def same_tender(a: Tender, b: Tender) -> bool:

    # Identifiants identiques dans la même source
    if (
        a.rfp_id
        and b.rfp_id
        and a.source == b.source
        and a.rfp_id == b.rfp_id
    ):
        return True

    # Documents identiques
    if (
        a.raw_text.strip()
        and b.raw_text.strip()
        and content_hash(a) == content_hash(b)
    ):
        return True

    # Comparaison floue : seulement si les organisations
    # sont connues et suffisamment similaires.
    if not a.organization or not b.organization:
        return False

    organization_similarity = fuzz.ratio(
        normalize_text(a.organization),
        normalize_text(b.organization)
    )

    title_similarity = fuzz.ratio(
        normalize_text(a.title),
        normalize_text(b.title)
    )

    return (
        organization_similarity >= 95
        and title_similarity >= 92
    )


def deduplicate_tenders(
    tenders: list[Tender]
) -> tuple[list[Tender], list[dict]]:

    unique = []
    duplicates = []

    for tender in tenders:
        existing = next(
            (
                item for item in unique
                if same_tender(item, tender)
            ),
            None
        )

        if existing is None:
            unique.append(tender)
        else:
            duplicates.append({
                "rfp_id": tender.rfp_id,
                "duplicate_of": existing.rfp_id,
                "reason": "duplicate_detected"
            })

    return unique, duplicates
