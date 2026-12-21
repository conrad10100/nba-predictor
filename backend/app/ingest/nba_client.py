"""Thin wrapper over nba_api + ESPN with rate limiting and retries."""

import logging
import re
import time
import unicodedata
from datetime import date, datetime

import pandas as pd
import requests
from nba_api.stats.endpoints import leaguegamelog, playerindex, scheduleleaguev2

log = logging.getLogger(__name__)

REQUEST_GAP_S = 1.0
_last_call = 0.0

ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
# ESPN abbreviations that differ from the NBA's.
ESPN_TO_NBA_ABBR = {"GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}


class EspnEmptyResponse(RuntimeError):
    pass


def _check_espn(resp, *args, **kwargs):
    """ESPN's CDN sometimes answers 200 with an empty or non-JSON body, or refuses with a 403/5xx page, instead of data.
    Say what came back, so the log shows the status code rather than a bare JSONDecodeError. A 404 passes through:
    the props feed answers 404 for a game with no props posted."""
    ctype = resp.headers.get("Content-Type", "")
    if resp.status_code == 404:
        return
    if not resp.ok or not resp.content or "json" not in ctype:
        raise EspnEmptyResponse(f"ESPN {resp.status_code} {ctype or 'no content-type'}, {len(resp.content)} bytes "
                                f"from {resp.url}: {resp.text[:120]!r}")


def _session(headers: dict | None = None) -> requests.Session:
    s = requests.Session()
    if headers:
        s.headers.update(headers)
    s.hooks["response"].append(_check_espn)
    return s


# A browser-like User-Agent: ESPN's CDN treats the default python-requests one as a bot and can serve it empty bodies.
_BROWSER = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 "
                          "Safari/537.36", "Accept": "application/json"}
# site.web.api.espn.com serves the same site API from a different edge.
_ALT_HOSTS = {"site.api.espn.com": "site.web.api.espn.com"}


CACHE_TTL_S = 300  # a run is a few minutes; never reuse a response across a longer gap


class _Espn:
    """ESPN GETs that fall back to other ways of asking when the CDN refuses one: the browser User-Agent first, then
    requests' default one, then the same path on the alternate host. On Dec 7-8 every request from Railway with the
    browser User-Agent came back unusable for a whole day, so one refused variant shouldn't stop the pipeline."""

    def __init__(self):
        self.variants = [("browser UA", _session(_BROWSER), False), ("default UA", _session(), False),
                         ("alternate host", _session(_BROWSER), True)]
        self.preferred = 0  # the variant that last worked goes first
        self.cache: dict[tuple, tuple[float, requests.Response]] = {}

    def get(self, url: str, **kwargs) -> requests.Response:
        """A response this run already got for the same URL and parameters within CACHE_TTL_S is reused: one run
        reads today's scoreboard for tip-off times, game lines and props, which is one request instead of three."""
        key = (url, tuple(sorted((kwargs.get("params") or {}).items())))
        hit = self.cache.get(key)
        if hit and time.monotonic() - hit[0] < CACHE_TTL_S:
            return hit[1]
        resp = self._fetch(url, **kwargs)
        self.cache[key] = (time.monotonic(), resp)
        return resp

    def _fetch(self, url: str, **kwargs) -> requests.Response:
        order = [self.preferred] + [i for i in range(len(self.variants)) if i != self.preferred]
        errors = []
        for i in order:
            name, session, alt = self.variants[i]
            target = url
            if alt:
                host = next((h for h in _ALT_HOSTS if f"//{h}/" in url), None)
                if host is None:
                    continue
                target = url.replace(f"//{host}/", f"//{_ALT_HOSTS[host]}/", 1)
            try:
                resp = session.get(target, **kwargs)
            except (EspnEmptyResponse, requests.RequestException) as e:
                errors.append(f"{name}: {e}")
                continue
            if errors:
                log.warning("ESPN: %s worked after %s", name, "; ".join(errors))
            self.preferred = i
            return resp
        raise EspnEmptyResponse(" | ".join(errors))


_espn = _Espn()


def _call(fn, retries: int = 4):
    global _last_call
    for attempt in range(retries):
        wait = REQUEST_GAP_S - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        try:
            _last_call = time.monotonic()
            return fn()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))


def player_game_logs(season: str) -> pd.DataFrame:
    return _call(lambda: leaguegamelog.LeagueGameLog(season=season, player_or_team_abbreviation="P", timeout=60).get_data_frames()[0])


def team_game_logs(season: str) -> pd.DataFrame:
    return _call(lambda: leaguegamelog.LeagueGameLog(season=season, player_or_team_abbreviation="T", timeout=60).get_data_frames()[0])


def season_schedule(season: str) -> pd.DataFrame:
    return _call(lambda: scheduleleaguev2.ScheduleLeagueV2(season=season, timeout=60).get_data_frames()[0])


def player_index(season: str) -> pd.DataFrame:
    return _call(lambda: playerindex.PlayerIndex(season=season, timeout=60).get_data_frames()[0])


def espn_injuries() -> list[dict]:
    """Flat list of {name, team, status, detail, date} from ESPN's public injury feed."""
    data = _call(lambda: _espn.get(ESPN_INJURIES_URL, timeout=30).json())
    out = []
    for team in data.get("injuries", []):
        for inj in team.get("injuries", []):
            out.append({
                "name": inj["athlete"]["displayName"],
                "team": team.get("displayName"),
                "status": inj.get("status", "Unknown"),
                "detail": inj.get("shortComment") or inj.get("longComment"),
            })
    return out


def espn_game_lines(on: date) -> list[dict]:
    """Spread and total for each game on a date that still has odds posted: [{home, away, home_spread, total, provider}]."""
    data = _call(lambda: _espn.get(ESPN_SCOREBOARD_URL, params={"dates": on.strftime("%Y%m%d")}, timeout=30).json())
    out = []
    for event in data.get("events", []):
        comp = event["competitions"][0]
        odds = (comp.get("odds") or [{}])[0]
        if odds.get("overUnder") is None or not odds.get("details"):
            continue
        side = {t["homeAway"]: ESPN_TO_NBA_ABBR.get(t["team"]["abbreviation"], t["team"]["abbreviation"]) for t in comp["competitors"]}
        home_spread = _home_spread(odds["details"], side["home"])
        if home_spread is None:
            continue
        out.append({"home": side["home"], "away": side["away"], "home_spread": home_spread,
                    "total": float(odds["overUnder"]), "provider": (odds.get("provider") or {}).get("name")})
    return out


def espn_tipoffs(on: date) -> list[dict]:
    """Each game on a date with its scheduled tip-off: [{home, away, state, completed, start}]. `start` is a
    timezone-aware UTC datetime, `state` ESPN's pre / in / post, `completed` True once the game is over (a postponed
    game is "post" but not completed)."""
    data = _call(lambda: _espn.get(ESPN_SCOREBOARD_URL, params={"dates": on.strftime("%Y%m%d")}, timeout=30).json())
    out = []
    for event in data.get("events", []):
        comp = event["competitions"][0]
        side = {t["homeAway"]: ESPN_TO_NBA_ABBR.get(t["team"]["abbreviation"], t["team"]["abbreviation"]) for t in comp["competitors"]}
        out.append({"home": side["home"], "away": side["away"], "state": event["status"]["type"]["state"],
                    "completed": bool(event["status"]["type"].get("completed")), "start": parse_espn_time(event["date"])})
    return out


def parse_espn_time(value: str) -> datetime:
    """ESPN writes times like "2026-11-19T00:30Z" (no seconds), which older Pythons' fromisoformat rejects."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


ESPN_SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"


def espn_box_scores(on: date, matchups: set[tuple[str, str]] | None = None) -> list[dict]:
    """Box scores for a date's finished games, from ESPN (fallback when stats.nba.com is unreachable).

    [{home, away, periods, players: [{name, team, min, pts, fgm, fga, ...}]}] with NBA team abbreviations.
    `matchups`: only these (home, away) games, so the other games' box scores aren't downloaded.
    """
    board = _call(lambda: _espn.get(ESPN_SCOREBOARD_URL, params={"dates": on.strftime("%Y%m%d")}, timeout=30).json())
    out = []
    for event in board.get("events", []):
        status = event["status"]
        if not status["type"].get("completed"):
            continue
        comp = event["competitions"][0]
        side = {t["homeAway"]: ESPN_TO_NBA_ABBR.get(t["team"]["abbreviation"], t["team"]["abbreviation"]) for t in comp["competitors"]}
        if matchups is not None and (side["home"], side["away"]) not in matchups:
            continue
        summary = _call(lambda: _espn.get(ESPN_SUMMARY_URL, params={"event": event["id"]}, timeout=30).json())
        players = []
        for team in summary.get("boxscore", {}).get("players", []):
            abbr = ESPN_TO_NBA_ABBR.get(team["team"]["abbreviation"], team["team"]["abbreviation"])
            block = team["statistics"][0]
            for a in block["athletes"]:
                if not a.get("stats"):  # did not play
                    continue
                v = dict(zip(block["keys"], a["stats"]))
                fgm, fga = _made_attempted(v["fieldGoalsMade-fieldGoalsAttempted"])
                fg3m, fg3a = _made_attempted(v["threePointFieldGoalsMade-threePointFieldGoalsAttempted"])
                ftm, fta = _made_attempted(v["freeThrowsMade-freeThrowsAttempted"])
                players.append({
                    "name": a["athlete"]["displayName"], "team": abbr, "min": _float(v["minutes"]) or 0.0,
                    "pts": int(v["points"]), "reb": int(v["rebounds"]), "oreb": int(v["offensiveRebounds"]),
                    "dreb": int(v["defensiveRebounds"]), "ast": int(v["assists"]), "stl": int(v["steals"]), "blk": int(v["blocks"]),
                    "tov": int(v["turnovers"]), "pf": int(v["fouls"]), "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
                    "ftm": ftm, "fta": fta, "plus_minus": _float(v.get("plusMinus")),
                })
        # Team turnovers (e.g. shot-clock violations) aren't charged to a player, so take the team total from the team box.
        team_tov = {ESPN_TO_NBA_ABBR.get(t["team"]["abbreviation"], t["team"]["abbreviation"]):
                    int({x["name"]: x["displayValue"] for x in t["statistics"]}.get("totalTurnovers", 0))
                    for t in summary.get("boxscore", {}).get("teams", [])}
        out.append({"home": side["home"], "away": side["away"], "periods": max(4, int(status.get("period") or 4)),
                    "players": players, "team_tov": team_tov})
    return out


BBREF_ADVANCED_URL = "https://www.basketball-reference.com/leagues/NBA_{end_year}_advanced.html"
# Basketball-Reference abbreviations that differ from the NBA's.
BBREF_TO_NBA_ABBR = {"BRK": "BKN", "CHO": "CHA", "PHO": "PHX"}
_CELL_RE = re.compile(r'<t[hd][^>]*data-stat="([^"]+)"[^>]*>(.*?)</t[hd]>', re.S)
_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
_SLUG_RE = re.compile(r'data-append-csv="([^"]+)"')


def bbref_defense(season: str) -> list[dict]:
    """[{name, slug, team, minutes, dbpm}] for every player in a season's Basketball-Reference advanced table.

    One request per season. A player who changed teams appears once, with their combined line.
    """
    end_year = int(season[:4]) + 1
    resp = _call(lambda: requests.get(BBREF_ADVANCED_URL.format(end_year=end_year), timeout=30,
                                      headers={"User-Agent": "Mozilla/5.0 (compatible; nba-predictor)"}))
    resp.raise_for_status()
    # The page is UTF-8 but its headers don't say so, and requests would fall back to Latin-1 (Jokić -> JokiÄ\x87).
    return parse_bbref_advanced(resp.content.decode("utf-8", errors="replace"))


def parse_bbref_advanced(html: str) -> list[dict]:
    start = html.find('id="advanced')
    body = html[start:] if start >= 0 else html
    end = body.find("</table>")
    body = body[: end if end >= 0 else None]
    out, seen = [], set()
    for row in _ROW_RE.findall(body):
        cells = {k: re.sub(r"<[^>]+>", "", v).strip() for k, v in _CELL_RE.findall(row)}
        name = cells.get("name_display") or cells.get("player")
        dbpm, minutes = _float(cells.get("dbpm")), _float(cells.get("mp"))
        slug = (_SLUG_RE.search(row) or [None, name])[1]
        if not name or dbpm is None or minutes is None or slug in seen or name == "League Average":
            continue
        seen.add(slug)  # combined line (TOT / 2TM) comes first for players who changed teams
        team = cells.get("team_name_abbr") or cells.get("team_id") or ""
        out.append({"name": name.rstrip("*"), "slug": slug, "team": BBREF_TO_NBA_ABBR.get(team, team), "minutes": minutes, "dbpm": dbpm})
    return out


def _made_attempted(v: str) -> tuple[int, int]:
    made, attempted = v.split("-")
    return int(made), int(attempted)


ESPN_CORE_URL ="https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
ESPN_ROSTER_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team_id}/roster"
DRAFTKINGS_PROVIDER_ID = 100  # ESPN's odds provider id for DraftKings
# ESPN prop market name -> our stat. Each player gets two rows per market (over and under) at the same line.
PROP_MARKETS = {"Total Points": "pts", "Total Rebounds": "reb", "Total Assists": "ast"}


def espn_player_props(on: date) -> list[dict]:
    """DraftKings over/under lines for points, rebounds and assists on a date's games, via ESPN.

    [{home, away, state, espn_team_ids, espn_athlete_id, target, line, open_line, updated}]. `state` is the game's
    ESPN state (pre / in / post). Once a game is over ESPN keeps showing the last pre-game (closing) line.
    """
    board = _call(lambda: _espn.get(ESPN_SCOREBOARD_URL, params={"dates": on.strftime("%Y%m%d")}, timeout=30).json())
    out = []
    for event in board.get("events", []):
        comp = event["competitions"][0]
        side = {t["homeAway"]: t["team"] for t in comp["competitors"]}
        abbr = {k: ESPN_TO_NBA_ABBR.get(t["abbreviation"], t["abbreviation"]) for k, t in side.items()}
        # ESPN lists each player's line as a pair of entries without saying which side is which: the over comes
        # first, then the under (checked against the over-only "Milestones" markets' prices).
        pairs: dict[tuple[int, str], list[dict]] = {}
        for item in _prop_bets(event["id"]):
            target = PROP_MARKETS.get(item.get("type", {}).get("name"))
            athlete = _ref_id(item.get("athlete", {}).get("$ref", ""), "athletes")
            if target is None or athlete is None or (item.get("current") or {}).get("target", {}).get("value") is None:
                continue
            pairs.setdefault((athlete, target), []).append(item)
        for (athlete, target), items in pairs.items():
            first = items[0]
            same_line = len(items) == 2 and items[1]["current"]["target"]["value"] == first["current"]["target"]["value"]
            out.append({
                "home": abbr["home"], "away": abbr["away"], "state": event["status"]["type"]["state"],
                "espn_team_ids": [side["home"]["id"], side["away"]["id"]], "espn_athlete_id": athlete, "target": target,
                "line": float(first["current"]["target"]["value"]),
                "open_line": _float((first.get("open") or {}).get("target", {}).get("value")),
                "over_odds": _american(first) if same_line else None, "under_odds": _american(items[1]) if same_line else None,
                "updated": first.get("lastUpdated"),
            })
    return out


def _american(item: dict) -> int | None:
    v = str(((item.get("odds") or {}).get("american") or {}).get("value", "")).strip().upper()
    if v in ("EVEN", "EV"):
        return 100
    try:
        return int(float(v))
    except ValueError:
        return None


def _prop_bets(event_id: str) -> list[dict]:
    url = f"{ESPN_CORE_URL}/events/{event_id}/competitions/{event_id}/odds/{DRAFTKINGS_PROVIDER_ID}/propBets"
    items, page = [], 1
    while True:
        resp = _call(lambda: _espn.get(url, params={"lang": "en", "region": "us", "limit": 1000, "page": page}, timeout=30))
        if resp.status_code == 404:  # no props posted for this game
            return items
        data = resp.json()
        items += data.get("items", [])
        if page >= data.get("pageCount", 1):
            return items
        page += 1


def espn_team_roster(espn_team_id: str) -> dict[int, str]:
    """{espn athlete id: display name} for a team's current roster."""
    data = _call(lambda: _espn.get(ESPN_ROSTER_URL.format(team_id=espn_team_id), timeout=30).json())
    return {int(a["id"]): a["displayName"] for a in data.get("athletes", [])}


def espn_athlete_name(espn_athlete_id: int) -> str | None:
    """Look up one athlete, e.g. a player traded since the game (no longer on that team's roster)."""
    resp = _call(lambda: _espn.get(f"{ESPN_CORE_URL}/athletes/{espn_athlete_id}", params={"lang": "en", "region": "us"}, timeout=30))
    return resp.json().get("displayName") if resp.ok else None


def _ref_id(ref: str, kind: str) -> int | None:
    m = re.search(rf"/{kind}/(\d+)", ref)
    return int(m.group(1)) if m else None


def _float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _home_spread(details: str, home: str) -> float | None:
    """'DET -9.5' with WAS at home -> +9.5; 'EVEN' -> 0."""
    if details.strip().upper() in ("EVEN", "PK", "PICK"):
        return 0.0
    m = re.match(r"^([A-Z]+)\s+([-+]?\d+(?:\.\d+)?)$", details.strip())
    if not m:
        return None
    favorite = ESPN_TO_NBA_ABBR.get(m.group(1), m.group(1))
    line = float(m.group(2))
    return line if favorite == home else -line


def normalize_name(name: str) -> str:
    """'Luka Dončić Jr.' -> 'luka doncic' so ESPN and NBA names can be matched."""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = re.sub(r"[.'\-]", "", name.lower())
    name = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", name)
    return " ".join(name.split())
