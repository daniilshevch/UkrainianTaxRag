"""Laws from the open data API of the Verkhovna Rada (data.rada.gov.ua, CC BY 4.0).

The API allows scripts that identify themselves as "OpenData". If it refuses a request,
the error is reported and nothing is retried: the limits must not be worked around.
"""

import json
import time
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from tax_rag.parsing.law import read_metadata

BASE_URL = "https://data.rada.gov.ua/laws"
USER_AGENT = "OpenData"
# The documented limit is one request per 5-7 seconds from 8:00 to 20:00 and 60 per minute
# at other times. A few documents do not need the faster rate, so the pause is always the same.
PAUSE_SECONDS = 6.0


class RadaApiError(RuntimeError):
    """The API refused the request or returned something unexpected."""


def http_get(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=120) as response:
            return response.read()
    except HTTPError as error:
        hint = " The request limit is reached, try again later." if error.code == 429 else ""
        raise RadaApiError(f"{url} returned HTTP {error.code}.{hint}") from error


class RadaClient:
    """Downloads law revisions; anything already in the cache is not requested again."""

    def __init__(
        self,
        cache_dir: Path,
        get: Callable[[str], bytes] = http_get,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._cache_dir = cache_dir
        self._get = get
        self._sleep = sleep
        self._has_requested = False

    def fetch_law(self, nreg: str, on: date) -> Path:
        """Return the file with the revision that is in force on the given day."""
        card = self._fetch_card(nreg)
        revision = revision_in_force(card, on)
        path = self._cache_dir / f"{_file_name(nreg)}_{revision}.html"
        if path.exists():
            return path

        url = f"{BASE_URL}/show/{quote(nreg)}"
        if revision != _to_date(card["datred"]):
            url += f"/ed{revision:%Y%m%d}"
        source = self._request(url)
        try:
            received = read_metadata(source)
        except ValueError as error:
            raise RadaApiError(f"{url} did not return a law page: {error}") from error
        if received != (nreg, revision):
            raise RadaApiError(f"{url} returned {received}, expected {(nreg, revision)}")
        _write(path, source)
        return path

    def _fetch_card(self, nreg: str) -> dict:
        """Return the document card with the list of revisions, at most a day old."""
        path = self._cache_dir / f"{_file_name(nreg)}_card.json"
        if path.exists() and datetime.fromtimestamp(path.stat().st_mtime).date() == date.today():
            return json.loads(path.read_bytes())
        url = f"{BASE_URL}/card/{quote(nreg)}.json"
        source = self._request(url)
        try:
            card = json.loads(source)
        except ValueError as error:
            raise RadaApiError(f"{url} did not return JSON") from error
        _write(path, source)
        return card

    def _request(self, url: str) -> bytes:
        if self._has_requested:
            self._sleep(PAUSE_SECONDS)
        self._has_requested = True
        return self._get(url)


def revision_in_force(card: dict, on: date) -> date:
    """Return the date of the latest revision that starts on or before the given day."""
    started = [d for d in (_to_date(item["datred"]) for item in card["eds"]) if d <= on]
    if not started:
        raise ValueError(f"{card['nreg']} has no revision in force on {on}")
    return max(started)


def _to_date(value: int) -> date:
    return datetime.strptime(str(value), "%Y%m%d").date()


def _file_name(nreg: str) -> str:
    return nreg.replace("/", "_")  # Some numbers contain a slash: "254к/96-вр"


def _write(path: Path, content: bytes) -> None:
    """Write through a temporary file, so an interrupted run leaves no broken cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes(content)
    temporary.replace(path)
