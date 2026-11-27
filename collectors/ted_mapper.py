
from datetime import date

from schemas.tender import Tender
import pycountry



COUNTRY_CODES = {
    "FRA": "France",
    "BEL": "Belgium",
    "DEU": "Germany",
    "ESP": "Spain",
    "ITA": "Italy",
    "NLD": "Netherlands",
    "LUX": "Luxembourg",
}


def extract_text(value) -> str | None:
    if value is None:
        return None

    if isinstance(value, str):
        return value.strip() or None

    if isinstance(value, list):
        for item in value:
            result = extract_text(item)
            if result:
                return result
        return None

    if isinstance(value, dict):
        for lang in ("eng", "fra", "en", "fr"):
            if lang in value:
                result = extract_text(value[lang])
                if result:
                    return result

        for item in value.values():
            result = extract_text(item)
            if result:
                return result

    return None


def parse_date(value) -> date | None:
    text = extract_text(value)

    if not text:
        return None

    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def map_ted_notice(notice: dict) -> Tender:

    publication_number = extract_text(
        notice.get("publication-number")
    )

    if not publication_number:
        raise ValueError(
            "Avis TED sans publication-number"
        )

    title = extract_text(
        notice.get("notice-title")
    ) or f"TED Notice {publication_number}"

    organization = extract_text(
        notice.get("buyer-name")
    )

    country = normalize_country(
        notice.get("buyer-country")
    )

    publication_date = parse_date(
        notice.get("publication-date")
    )

    # Une notice TED n'est pas nécessairement
    # une opportunité ouverte.
    # La deadline sera extraite du document
    # détaillé dans l'étape suivante.

    return Tender(
        rfp_id=f"TED-{publication_number}",
        title=title,
        organization=organization,
        prospect=organization,
        country=country,
        publication_date=publication_date,
        deadline=None,
        budget=None,
        description=title,
        requirements=[],
        source="TED",
        source_url=(
            f"https://ted.europa.eu/en/notice/"
            f"{publication_number}"
        ),
        raw_text=title,
    )
def normalize_country(value: str | None) -> str | None:
    code = extract_text(value)

    if not code:
        return None

    country = pycountry.countries.get(alpha_3=code.upper())

    if country:
        return country.name

    country = pycountry.countries.get(alpha_2=code.upper())

    if country:
        return country.name

    return code