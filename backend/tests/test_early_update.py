"""Refresh ticks with no game about to tip pull injuries and DraftKings lines early, and only re-predict when the injury
report changed. The morning run retries ESPN feeds that fail."""

from datetime import date

from jobs import daily

DAY = date(2026, 12, 7)


def _stub_feeds(monkeypatch, calls, fail_first=()):
    failures = {name: 1 for name in fail_first}

    def feed(name, result):
        def fn(*a, **k):
            calls.append(name)
            if failures.get(name):
                failures[name] -= 1
                raise ValueError("Expecting value: line 1 column 1 (char 0)")
            return result
        return fn

    monkeypatch.setattr(daily, "load_injuries", feed("injuries", (3, [])))
    monkeypatch.setattr(daily, "load_game_lines", feed("lines", 4))
    monkeypatch.setattr(daily, "load_player_props", feed("props", (250, [], {"g1", "g2"})))
    monkeypatch.setattr(daily, "dates_missing_props", lambda *a: [])


def test_morning_retries_only_the_feeds_that_failed(monkeypatch):
    calls, sleeps = [], []
    _stub_feeds(monkeypatch, calls, fail_first=("injuries", "props"))
    monkeypatch.setattr(daily.time, "sleep", sleeps.append)
    pre = daily._load_espn_feeds(DAY, refresh_only=False, retry_waits=(60, 120))
    assert calls == ["injuries", "lines", "props", "injuries", "props"]
    assert sleeps == [60] and pre == {"g1", "g2"}


def test_refresh_does_not_wait_on_a_failed_feed(monkeypatch):
    calls, sleeps = [], []
    _stub_feeds(monkeypatch, calls, fail_first=("props",))
    monkeypatch.setattr(daily.time, "sleep", sleeps.append)
    assert daily._load_espn_feeds(DAY, refresh_only=True) == set()
    assert calls == ["injuries", "lines", "props"] and sleeps == []


def _stub_early(monkeypatch, before, after, has_predictions=True):
    reports = iter([before, after])
    predicted, frozen = [], []
    monkeypatch.setattr(daily, "init_db", lambda: None)
    monkeypatch.setattr(daily, "_injury_statuses", lambda today: next(reports))
    monkeypatch.setattr(daily, "_load_espn_feeds", lambda today, refresh_only: {"g1", "g2"})
    monkeypatch.setattr(daily, "_has_predictions", lambda today, started: has_predictions)
    monkeypatch.setattr(daily, "load_frames", lambda: "frames")
    monkeypatch.setattr(daily, "predict_slate", lambda fr, on, persist, started: predicted.append(started) or {"predictions": [1, 2]})
    monkeypatch.setattr(daily.top5, "settled_games", lambda today: {"g2"})
    monkeypatch.setattr(daily, "snapshot_pregame", lambda games, phases: frozen.append((games, phases)) or 10)
    monkeypatch.setattr(daily.top5, "record_seen", lambda today: 5)
    return predicted, frozen


def test_unchanged_injury_report_keeps_predictions_but_refreshes_the_board(monkeypatch):
    predicted, frozen = _stub_early(monkeypatch, {1: "Out"}, {1: "Out"})
    daily.early_update(DAY, {"g0"})
    assert predicted == []
    assert frozen == [({"g1"}, ("final",))]  # a settled game's picks are never re-frozen


def test_injury_news_re_predicts_games_not_started(monkeypatch):
    predicted, frozen = _stub_early(monkeypatch, {1: "Out"}, {1: "Out", 2: "Questionable"})
    daily.early_update(DAY, {"g0"})
    assert predicted == [{"g0"}] and frozen == [({"g1"}, ("final",))]


def test_no_predictions_yet_predicts(monkeypatch):
    predicted, _ = _stub_early(monkeypatch, {}, {}, has_predictions=False)
    daily.early_update(DAY)
    assert len(predicted) == 1
