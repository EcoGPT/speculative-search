"""Search providers. Any async function with this shape works:

    async def search(query: str, *, recency: Recency | None, max_results: int) -> Sequence[SearchResult]

Pick the fastest search API you can get: the whole trick is that the search
finishes inside the time the turn was going to spend anyway. A provider that
takes two seconds leaves nothing to overlap.

The adapters below follow each provider's public HTTP API. Check them against
the provider's current docs before you rely on one; response fields change.
"""

from __future__ import annotations

from typing import Sequence

import httpx

from .contract import Recency
from .orchestrator import SearchResult

_BRAVE_FRESHNESS = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}
_SEARXNG_RANGE = {"day": "day", "week": "week", "month": "month", "year": "year"}


class BraveSearch:
    """Brave Search API (https://api.search.brave.com)."""

    def __init__(self, api_key: str, *, client: httpx.AsyncClient | None = None) -> None:
        self._client = client or httpx.AsyncClient()
        self._headers = {"x-subscription-token": api_key, "accept": "application/json"}

    async def __call__(
        self, query: str, *, recency: Recency | None, max_results: int
    ) -> Sequence[SearchResult]:
        params = {"q": query, "count": str(max_results)}
        if recency is not None:
            params["freshness"] = _BRAVE_FRESHNESS[recency]
        response = await self._client.get(
            "https://api.search.brave.com/res/v1/web/search", params=params, headers=self._headers
        )
        response.raise_for_status()
        rows = (response.json().get("web") or {}).get("results") or []
        return [
            SearchResult(
                title=row.get("title", ""),
                url=row["url"],
                snippet=row.get("description", ""),
                published_at=row.get("page_age"),
            )
            for row in rows
            if row.get("url")
        ]


class SearxngSearch:
    """A self-hosted SearXNG instance with the JSON format enabled."""

    def __init__(self, base_url: str, *, client: httpx.AsyncClient | None = None) -> None:
        self._client = client or httpx.AsyncClient()
        self._base_url = base_url.rstrip("/")

    async def __call__(
        self, query: str, *, recency: Recency | None, max_results: int
    ) -> Sequence[SearchResult]:
        params = {"q": query, "format": "json"}
        if recency is not None:
            params["time_range"] = _SEARXNG_RANGE[recency]
        response = await self._client.get(f"{self._base_url}/search", params=params)
        response.raise_for_status()
        rows = response.json().get("results") or []
        return [
            SearchResult(
                title=row.get("title", ""),
                url=row["url"],
                snippet=row.get("content", ""),
                published_at=row.get("publishedDate"),
            )
            for row in rows[:max_results]
            if row.get("url")
        ]
