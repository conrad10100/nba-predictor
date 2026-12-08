"""ESPN requests fall back to another User-Agent or host when the CDN refuses one, and say what came back."""

import pytest
import requests

from app.ingest import nba_client


def _resp(status, body=b'{"ok": 1}', ctype="application/json", url="https://site.api.espn.com/x"):
    r = requests.Response()
    r.status_code, r._content, r.url = status, body, url
    r.headers["Content-Type"] = ctype
    return r


def test_refusals_raise_with_the_status_but_404_passes():
    with pytest.raises(nba_client.EspnEmptyResponse, match="403"):
        nba_client._check_espn(_resp(403, b"<html>denied</html>", "text/html"))
    with pytest.raises(nba_client.EspnEmptyResponse, match="200"):
        nba_client._check_espn(_resp(200, b""))
    nba_client._check_espn(_resp(404, b"", "text/html"))  # props: none posted for this game
    nba_client._check_espn(_resp(200))


class _Session:
    def __init__(self, result):
        self.result, self.urls = result, []

    def get(self, url, **kw):
        self.urls.append(url)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_falls_back_and_remembers_what_worked():
    espn = nba_client._Espn()
    refused = nba_client.EspnEmptyResponse("ESPN 403 text/html")
    browser, default, alt = _Session(refused), _Session(refused), _Session(_resp(200))
    espn.variants = [("browser UA", browser, False), ("default UA", default, False), ("alternate host", alt, True)]
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
    assert espn.get(url).status_code == 200
    assert alt.urls == ["https://site.web.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"]
    espn.get(url)
    assert len(browser.urls) == 1 and len(alt.urls) == 2  # the working variant goes first next time


def test_core_api_has_no_alternate_host_and_raises_every_error():
    espn = nba_client._Espn()
    refused = nba_client.EspnEmptyResponse("ESPN 403")
    alt = _Session(_resp(200))
    espn.variants = [("browser UA", _Session(refused), False), ("default UA", _Session(refused), False),
                     ("alternate host", alt, True)]
    with pytest.raises(nba_client.EspnEmptyResponse, match="browser UA.*default UA"):
        espn.get("https://sports.core.api.espn.com/v2/x")
    assert alt.urls == []
