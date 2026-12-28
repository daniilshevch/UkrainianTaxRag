import io
import json
import os
from datetime import date
from urllib.error import HTTPError

import pytest

from tax_rag.sources import rada
from tax_rag.sources.rada import RadaApiError, RadaClient, http_get, revision_in_force

CARD = {
    "nreg": "2755-17",
    "datred": 20261213,
    "eds": [{"datred": 20261213}, {"datred": 20101202}, {"datred": 20270101}],
}
CARD_URL = "https://data.rada.gov.ua/laws/card/2755-17.json"
SHOW_URL = "https://data.rada.gov.ua/laws/show/2755-17"


def page(revision: str, nreg: str = "2755-17") -> bytes:
    return f"""<html><head><meta name="Nreg" content="{nreg}">
    <meta name="DocumentDate" content="{revision} 17:16:00 GMT"></head></html>""".encode()


class FakeApi:
    def __init__(self, responses: dict[str, bytes]) -> None:
        self.responses = responses
        self.log: list[str | float] = []

    def get(self, url: str) -> bytes:
        self.log.append(url)
        return self.responses[url]


def client_for(tmp_path, responses) -> tuple[RadaClient, FakeApi]:
    api = FakeApi({CARD_URL: json.dumps(CARD).encode(), **responses})
    return RadaClient(tmp_path, get=api.get, sleep=api.log.append), api


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 12, 28), date(2026, 12, 13)),
        (date(2026, 12, 31), date(2026, 12, 13)),
        (date(2027, 1, 1), date(2027, 1, 1)),
        (date(2015, 6, 1), date(2010, 12, 2)),
    ],
)
def test_revision_in_force(day, expected):
    assert revision_in_force(CARD, day) == expected


def test_day_before_the_first_revision_is_an_error():
    with pytest.raises(ValueError, match="no revision"):
        revision_in_force(CARD, date(2010, 1, 1))


def test_current_revision_is_downloaded_with_a_pause_between_requests(tmp_path):
    content = page("Sun, 13 Dec 2026")
    client, api = client_for(tmp_path, {SHOW_URL: content})
    path = client.fetch_law("2755-17", date(2026, 12, 28))
    assert path.name == "2755-17_2026-12-13.html"
    assert path.read_bytes() == content
    assert api.log == [CARD_URL, rada.PAUSE_SECONDS, SHOW_URL]


def test_other_revision_has_its_own_url(tmp_path):
    client, api = client_for(tmp_path, {f"{SHOW_URL}/ed20270101": page("Fri, 01 Jan 2027")})
    path = client.fetch_law("2755-17", date(2027, 2, 1))
    assert path.name == "2755-17_2027-01-01.html"


def test_cached_files_are_not_requested_again(tmp_path):
    client, api = client_for(tmp_path, {SHOW_URL: page("Sun, 13 Dec 2026")})
    first = client.fetch_law("2755-17", date(2026, 12, 28))
    api.log.clear()
    assert client.fetch_law("2755-17", date(2026, 12, 28)) == first
    assert api.log == []


def test_old_card_is_refreshed(tmp_path):
    client, api = client_for(tmp_path, {SHOW_URL: page("Sun, 13 Dec 2026")})
    client.fetch_law("2755-17", date(2026, 12, 28))
    os.utime(tmp_path / "2755-17_card.json", (0, 0))
    api.log.clear()
    client.fetch_law("2755-17", date(2026, 12, 28))
    assert CARD_URL in api.log
    assert SHOW_URL not in api.log


@pytest.mark.parametrize(
    "content",
    [b"<html><body>Too many requests</body></html>", page("Fri, 01 Jan 2027")],
)
def test_unexpected_page_is_not_cached(tmp_path, content):
    client, _ = client_for(tmp_path, {SHOW_URL: content})
    with pytest.raises(RadaApiError):
        client.fetch_law("2755-17", date(2026, 12, 28))
    assert [p.name for p in tmp_path.iterdir()] == ["2755-17_card.json"]


def test_http_get_identifies_itself_and_reports_the_limit(monkeypatch):
    requests = []

    def refuse(request, timeout):
        requests.append(request)
        raise HTTPError(request.full_url, 429, "Too Many Requests", {}, io.BytesIO())

    monkeypatch.setattr(rada, "urlopen", refuse)
    with pytest.raises(RadaApiError, match="429.*try again later"):
        http_get(SHOW_URL)
    assert [r.get_header("User-agent") for r in requests] == ["OpenData"]
