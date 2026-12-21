"""Supabase egress: a refresh that only touches tonight's games must not re-download the rest of the season."""

from datetime import date, timedelta

import pandas as pd
import pytest
from sqlalchemy import create_engine, update
from sqlalchemy.orm import sessionmaker

import app.db as db
import app.main as m
from app.models import Base, Game, HistoryCache, PickSnapshot, Player, PlayerGameStat, PlayerProp, Prediction, Team

D0 = date(2026, 12, 18)
DATES = [D0 + timedelta(days=i) for i in range(3)]
TONIGHT = DATES[-1]


@pytest.fixture
def engine(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(m, "SessionLocal", sessionmaker(engine))
    monkeypatch.setattr(m.top5, "SessionLocal", sessionmaker(engine))
    for name in ("_gate_state", "_data_cache", "_live_rows"):
        monkeypatch.setattr(m, name, {})
    db.upsert(Team.__table__, [{"id": i, "abbr": f"T{i}", "name": f"Team {i}", "conference": "East", "division": "X"} for i in (1, 2)])
    db.upsert(Player.__table__, [{"id": p, "name": f"P{p}", "team_id": 1} for p in (10, 11)])
    for i, d in enumerate(DATES):
        gid = f"g{i}"
        db.upsert(Game.__table__, [{"id": gid, "date": d, "season": "2026-27", "home_team_id": 1, "away_team_id": 2,
                                    "status": "scheduled" if d == TONIGHT else "final"}])
        for p in (10, 11):
            _predict(gid, d, p, 20.0 + p + i)
    return engine


def _predict(gid, d, player, predicted):
    row = {"player_id": player, "game_id": gid, "target": "pts", "game_date": d, "model_version": "v1",
           "predicted": predicted, "p10": predicted - 6, "p90": predicted + 6}
    line = {"line": 25.5, "open_line": 24.5, "over_odds": -110, "under_odds": -110}
    db.upsert(Prediction.__table__, [{**row, "actual": None if d == TONIGHT else 30.0}])
    db.upsert(PlayerProp.__table__, [{"player_id": player, "game_id": gid, "target": "pts", "espn_athlete_id": player, **line}])
    db.upsert(PickSnapshot.__table__, [{**row, **line, "phase": "final", "source": "pregame"}])


def _record_loads(monkeypatch):
    loads, real = [], m._load
    monkeypatch.setattr(m, "_load", lambda *a, dates=None, **k: loads.append(dates) or real(*a, dates=dates, **k))
    return loads


def _views():
    fp = m._read_fingerprint()  # unsettled, so a write shows at once
    return m._performance("live", "final", fp), m._picks(fp)


def test_only_changed_dates_are_read_again(engine, monkeypatch):
    loads = _record_loads(monkeypatch)
    _views()
    assert DATES in loads
    loads.clear()
    _predict("g2", TONIGHT, 10, 41.0)  # a refresh re-predicts tonight
    perf, picks = _views()
    live = [d for d in loads if d is not None]
    assert live and all(d == [TONIGHT] for d in live)
    assert picks.loc[(picks["date"] == str(TONIGHT)) & (picks["player_id"] == 10), "predicted"].item() == 41.0

    monkeypatch.setattr(m, "_data_cache", {})  # the same answer as reading everything from scratch
    monkeypatch.setattr(m, "_live_rows", {})
    perf2, picks2 = _views()
    assert perf == perf2
    pd.testing.assert_frame_equal(picks, picks2)


def test_trade_box_score_and_removed_date_are_picked_up(engine, monkeypatch):
    _views()
    with engine.begin() as c:
        c.execute(update(Player).where(Player.id == 10).values(team_id=2))
    # The API fingerprint doesn't cover rosters; marks are read whenever a job writes anything it does cover.
    _predict("g2", TONIGHT, 11, 35.0)
    _, picks = _views()
    assert set(picks.loc[picks["player_id"] == 10, "team"]) == {"T2"}

    before = m._live_marks()
    box = {c.name: 0 for c in PlayerGameStat.__table__.columns}
    db.upsert(PlayerGameStat.__table__, [{**box, "player_id": 10, "game_id": "g0", "team_id": 2, "opp_team_id": 1, "pts": 30}])
    after = m._live_marks()
    assert [d for d in after if after[d] != before[d]] == [DATES[0]]

    with engine.begin() as c:
        c.execute(Prediction.__table__.delete().where(Prediction.game_date == DATES[1]))
    _, picks = _views()
    assert str(DATES[1]) not in set(picks["date"])


def test_no_live_predictions(engine):
    with engine.begin() as c:
        c.execute(Prediction.__table__.delete())
    perf, picks = _views()
    assert picks.empty and perf["picks"] == []


def test_fetch_blob(engine):
    blob = bytes(range(256))
    db.upsert(HistoryCache.__table__, [{"name": "x", "fingerprint": "f", "data": blob}])
    with engine.connect() as c:
        assert db.fetch_blob(c, HistoryCache.data, HistoryCache.name == "x", HistoryCache.fingerprint == "f") == blob
        assert db.fetch_blob(c, HistoryCache.data, HistoryCache.name == "nope") is None
