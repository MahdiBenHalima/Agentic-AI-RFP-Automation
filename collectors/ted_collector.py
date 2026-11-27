
import time

import httpx


TED_SEARCH_URL = (
    "https://api.ted.europa.eu/v3/notices/search"
)

TED_FIELDS = [
    "publication-number",
    "publication-date",
    "notice-title",
    "buyer-name",
    "buyer-country",
]


class TEDCollectorError(Exception):
    pass


class TEDCollector:

    def __init__(
        self,
        timeout: float = 45,
        max_retries: int = 3
    ):
        self.timeout = timeout
        self.max_retries = max_retries

    def search(
        self,
        query: str,
        limit: int = 20,
        page: int = 1
    ) -> dict:

        if not 1 <= limit <= 250:
            raise ValueError(
                "limit doit être compris entre 1 et 250"
            )

        payload = {
            "query": query,
            "fields": TED_FIELDS,
            "page": page,
            "limit": limit,
            "paginationMode": "PAGE_NUMBER",
            "scope": "ALL",
        }

        for attempt in range(self.max_retries):
            try:
                with httpx.Client(
                    timeout=self.timeout,
                    follow_redirects=True
                ) as client:
                    response = client.post(
                        TED_SEARCH_URL,
                        json=payload,
                        headers={
                            "Accept": "application/json"
                        }
                    )

                # Les erreurs 4xx autres que 429
                # ne doivent pas être réessayées.
                if (
                    response.status_code == 429
                    or response.status_code >= 500
                ):
                    response.raise_for_status()

                response.raise_for_status()

                data = response.json()

                if not isinstance(
                    data.get("notices"), list
                ):
                    raise TEDCollectorError(
                        "Réponse TED inattendue"
                    )

                return data

            except (
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.HTTPStatusError
            ) as exc:

                retryable = (
                    not isinstance(
                        exc, httpx.HTTPStatusError
                    )
                    or exc.response.status_code == 429
                    or exc.response.status_code >= 500
                )

                if (
                    not retryable
                    or attempt == self.max_retries - 1
                ):
                    raise TEDCollectorError(
                        f"Échec de la collecte TED : {exc}"
                    ) from exc

                time.sleep(2 ** attempt)

        raise TEDCollectorError(
            "Nombre maximal de tentatives atteint"
        )

    def collect(
        self,
        query: str,
        max_pages: int = 3,
        page_size: int = 20
    ) -> list[dict]:

        if max_pages < 1:
            raise ValueError("max_pages doit être >= 1")

        notices = []
        seen_ids = set()

        for page in range(1, max_pages + 1):

            result = self.search(
                query=query,
                limit=page_size,
                page=page
            )

            batch = result["notices"]

            for notice in batch:
                identifier = notice.get(
                    "publication-number"
                )

                if not identifier:
                    continue

                if identifier not in seen_ids:
                    notices.append(notice)
                    seen_ids.add(identifier)

            if len(batch) < page_size:
                break

        return notices
