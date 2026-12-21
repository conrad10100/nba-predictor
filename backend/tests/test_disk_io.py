"""Supabase Disk IO: the API's change checks shouldn't re-read whole tables when nothing was written, and the jobs
shouldn't rewrite rows whose values didn't change."""

from datetime import date

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

import app.db as db
import app.main as m
from app.models import Base, Prediction

D = date(2026, 12, 20)


@pytest.fixture
def engine(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(m, "SessionLocal", sessionmaker(engine))
    monkeypatch.setattr(m, "_gate_state", {})
    return engine


def _pred(player_id, predicted, version="v1", actual=None, context=None):
    return {"player_id": player_id, "game_id": "g1", "target": "pts", "game_date": D, "model_version": version,
            "predicted": predicted, "p10": predicted - 5, "p90": predicted + 5, "actual": actual, "context": context}



def test_upsert_skips_unchanged_rows(engine):
    db.upsert(Prediction.__table__, [_pred(1, 20.0, context={"b2b": True}), _pred(2, 10.0)])
    writes = []
    event.listen(engine, "after_cursor_execute", lambda conn, cur, *a: writes.append(cur.rowcount))
    db.upsert(Prediction.__table__, [_pred(1, 20.0, context={"b2b": True}), _pred(2, 10.0)])
    assert writes == [0]  # same values: no row rewritten
    db.upsert(Prediction.__table__, [_pred(1, 20.0, context={"b2b": False}), _pred(2, 11.0, actual=9.0)])
    assert writes[-1] == 2
    with engine.connect() as c:
        rows = dict(c.execute(select(Prediction.player_id, Prediction.predicted)).all())
        ctx = c.execute(select(Prediction.context).where(Prediction.player_id == 1)).scalar()
    assert rows == {1: 20.0, 2: 11.0} and ctx == {"b2b": False}


def test_fingerprints_change_with_data(engine):
    live, bt = m._read_fingerprint()
    assert live[:3] == (0, None, None) and bt == (0, None, None)
    db.upsert(Prediction.__table__, [_pred(1, 20.0), _pred(2, 7.0, version=f"{m.BACKTEST_PREFIX}x")])
    live, bt = m._read_fingerprint()
    assert live[:3] == (1, 20.0, None) and bt == (1, 7.0, None)
    db.upsert(Prediction.__table__, [_pred(1, 20.0, actual=25.0)])
    assert m._read_fingerprint()[0][:3] == (1, 20.0, 25.0)
    assert len(m._history_fingerprint()) == 10


def test_gate_rereads_only_after_writes(engine, monkeypatch):
    counters, reads = [((1, 0, 0),)], []
    monkeypatch.setattr(m, "_write_counters", lambda s, tables: counters[0])

    def read(s):
        reads.append(1)
        return (len(reads),)

    assert m._gated("t", (), read) == (1,)
    assert m._gated("t", (), read) == (1,)  # nothing written: the table isn't read again
    counters[0] = ((2, 0, 0),)
    assert m._gated("t", (), read) == (2,)
    assert len(reads) == 2
