import gzip
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from datetime import date, timedelta
from threading import Lock

import numpy as np
import pandas as pd
from scipy.special import ndtr
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import BigInteger, and_, cast, func, select, text, true
from sqlalchemy.orm import aliased

from app.clock import today_et
from app.config import CORS_ORIGINS
from app.config import TARGETS as STAT_TARGETS
from app.db import SessionLocal
from app.features.build import Frames, load_frames
from app.init_db import init_db
from app.ml.backtest import VERSION_PREFIX as BACKTEST_PREFIX
from app.ml import top5
from app.ml.predict import Overrides, predict_slate
from app.models import (
    DailyEvaluation, DefenderRating, Game, GameLine, LockedGame, ModelConfig, ModelRun, PickSnapshot, Player, PlayerGameStat,
    PlayerProp, Prediction, Team, TeamGameStat, Top5Lock, Top5Seen,
)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()  # create any tables added since the last deploy (e.g. player_props) before serving
    threading.Thread(target=_refresh_loop, daemon=True).start()  # no visitor should pay for a rebuild
    yield


app = FastAPI(title="NBA Player Predictor", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])
app.add_middleware(GZipMiddleware, minimum_size=1000)  # the Performance payload is mostly repetitive pick rows

log = logging.getLogger("api")

FRAMES_TTL_S = 6 * 3600  # backstop only: history is reloaded as soon as _history_fingerprint changes
_frames: tuple[float, tuple, Frames] | None = None
_slate_cache: dict[tuple, dict] = {}
_lock = Lock()


HISTORY_TABLES = (Game, PlayerGameStat, TeamGameStat, Player, GameLine, DefenderRating)


def _history_fingerprint() -> tuple:
    """Changes whenever a job writes anything load_frames reads: box scores, games finishing or being scheduled,
    roster moves, game lines, defender ratings."""
    return _gated("history", HISTORY_TABLES, _read_history_fingerprint)


def _read_history_fingerprint(s) -> tuple:
    """One round trip, each table scanned once."""
    parts = [
        select(func.count(), func.count().filter(Game.status == "final")).select_from(Game),
        select(func.count()).select_from(PlayerGameStat),
        select(func.count()).select_from(TeamGameStat),
        select(func.count(), func.sum(Player.team_id)).select_from(Player),
        select(func.count(), func.sum(GameLine.home_spread), func.sum(GameLine.total)).select_from(GameLine),
        select(func.count()).select_from(DefenderRating),
    ]
    return _one_row(s, parts)


def _one_row(s, parts: list) -> tuple:
    """Run single-row aggregate selects as one query (a cross join of their one-row results), so each table is read
    once rather than once per aggregate as separate scalar subqueries would."""
    subs = [p.subquery() for p in parts]
    joined = subs[0]
    for sub in subs[1:]:
        joined = joined.join(sub, true())
    return tuple(s.execute(select(*[c for sub in subs for c in sub.c]).select_from(joined)).one())


# The fingerprints above and below each read whole tables (predictions alone is ~16 MB), and the Performance refresh
# loop asks for one every minute, all day. On the free compute that re-reading is what drained the Disk IO budget.
# So first ask Postgres how many rows each table has had inserted, updated or deleted: those counters live in the
# statistics views, cost nothing to read, and only move when something writes. The full fingerprint is only re-read
# after they move. (A write's counters can lag its commit by a few seconds; the next check catches it.)
_gate_state: dict[str, tuple] = {}
_gate_lock = Lock()


def _write_counters(s, tables) -> tuple | None:
    if s.bind.dialect.name != "postgresql":
        return None  # SQLite (tests, local dev): no counters, always read the fingerprint
    names = [t.__table__.name for t in tables]
    rows = s.execute(text(
        "select n.name, s.n_tup_ins, s.n_tup_upd, s.n_tup_del from unnest(cast(:names as text[])) n(name)"
        " left join pg_stat_user_tables s on s.relid = to_regclass(n.name) order by n.name"
    ), {"names": names}).all()
    return tuple(tuple(r) for r in rows)


def _gated(name: str, tables, read) -> tuple:
    """read(session), reused until one of `tables` has been written to."""
    with SessionLocal() as s:
        counters = _write_counters(s, tables)
        with _gate_lock:
            hit = _gate_state.get(name)
        if counters is not None and hit and hit[0] == counters:
            return hit[1]
        value = read(s)
    with _gate_lock:
        _gate_state[name] = (counters, value)
    return value


def frames() -> Frames:
    """The whole box-score history (several MB per read, the biggest single Supabase egress cost). It only changes
    when a job writes, so keep it in memory until the history fingerprint changes."""
    global _frames
    with _lock:
        fp = _history_fingerprint()
        if _frames is None or _frames[1] != fp or time.monotonic() - _frames[0] > FRAMES_TTL_S:
            _frames = (time.monotonic(), fp, load_frames())
            _slate_cache.clear()
        return _frames[2]


class SlateRequest(BaseModel):
    on: date | None = Field(None, alias="date")
    out: list[int] = []
    available: list[int] = []
    b2b: dict[int, bool] = {}


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/dates")
def upcoming_dates(days: int = 7):
    start = today_et()
    with SessionLocal() as s:
        rows = s.execute(
            select(Game.date, func.count()).where(Game.date >= start, Game.date < start + timedelta(days=days), Game.status == "scheduled")
            .group_by(Game.date).order_by(Game.date)
        ).all()
    return [{"date": d.isoformat(), "games": n} for d, n in rows]


@app.get("/api/slate")
def get_slate(on: date | None = Query(None, alias="date")):
    on = on or today_et()
    fr = frames()
    key = (on, None)
    if key not in _slate_cache:
        _slate_cache[key] = _run(fr, on, Overrides())
    return _slate_cache[key]


@app.post("/api/slate")
def post_slate(req: SlateRequest):
    """What-if: re-run the slate with players forced out/in and back-to-backs toggled."""
    return _run(frames(), req.on or today_et(), Overrides(out=set(req.out), available=set(req.available), b2b=req.b2b))


def _run(fr: Frames, on: date, overrides: Overrides) -> dict:
    try:
        return predict_slate(fr, on, overrides)
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@app.get("/api/players/{player_id}")
def player(player_id: int, games: int = 25):
    with SessionLocal() as s:
        p = s.get(Player, player_id)
        if p is None:
            raise HTTPException(404, "Player not found")
        team = s.get(Team, p.team_id) if p.team_id else None
        log = s.execute(
            select(Game.date, Game.id, PlayerGameStat.opp_team_id, PlayerGameStat.min, PlayerGameStat.pts, PlayerGameStat.reb,
                   PlayerGameStat.ast, PlayerGameStat.fga, PlayerGameStat.fta)
            .join(Game, Game.id == PlayerGameStat.game_id)
            .where(PlayerGameStat.player_id == player_id).order_by(Game.date.desc()).limit(games)
        ).all()
        preds = s.scalars(select(Prediction).where(Prediction.player_id == player_id).order_by(Prediction.game_date.desc()).limit(games * 3)).all()
        abbr = dict(s.execute(select(Team.id, Team.abbr)).all())

    by_game: dict[str, dict] = {}
    for pr in preds:
        by_game.setdefault(pr.game_id, {})[pr.target] = {"predicted": round(pr.predicted, 1), "p10": round(pr.p10, 1), "p90": round(pr.p90, 1)}
    return {
        "id": p.id, "name": p.name, "position": p.position, "team": team.abbr if team else None,
        "games": [
            {"date": r.date.isoformat(), "game_id": r.id, "opp": abbr.get(r.opp_team_id), "min": r.min, "pts": r.pts, "reb": r.reb,
             "ast": r.ast, "predicted": by_game.get(r.id)}
            for r in reversed(log)
        ],
    }


@app.get("/api/ab-test")
def ab_test():
    """Shadow test (A/B) of feature sets: live model vs. the shadow, this week and past weekly verdicts."""
    from app.ml import shadow

    return shadow.report(today_et())


@app.get("/api/model/metrics")
def metrics():
    with SessionLocal() as s:
        runs = s.execute(
            select(ModelRun.version, ModelRun.target, ModelRun.trained_at, ModelRun.mae, ModelRun.baseline_mae, ModelRun.rmse,
                   ModelRun.interval_coverage, ModelRun.promoted, ModelRun.n_train, ModelRun.n_holdout, ModelRun.feature_importance)
            .order_by(ModelRun.trained_at.desc()).limit(90)
        ).all()
        live = s.execute(
            select(Prediction.target, func.count(), func.avg(func.abs(Prediction.predicted - Prediction.actual)),
                   func.avg(func.abs(Prediction.baseline - Prediction.actual)))
            .where(Prediction.actual.is_not(None), Prediction.game_date >= today_et() - timedelta(days=30))
            .group_by(Prediction.target)
        ).all()
    latest = {}
    for r in runs:
        latest.setdefault(r.target, r)
    return {
        "latest": [
            {"target": r.target, "version": r.version, "trained_at": r.trained_at.isoformat(), "mae": r.mae, "baseline_mae": r.baseline_mae,
             "rmse": r.rmse, "interval_coverage": r.interval_coverage, "promoted": r.promoted, "n_train": r.n_train,
             "n_holdout": r.n_holdout, "top_features": dict(list(r.feature_importance.items())[:15])}
            for r in latest.values()
        ],
        "history": [
            {"target": r.target, "version": r.version, "trained_at": r.trained_at.isoformat(), "mae": r.mae, "baseline_mae": r.baseline_mae,
             "promoted": r.promoted}
            for r in reversed(runs)
        ],
        "live_30d": [{"target": t, "n": n, "mae": mae, "baseline_mae": base} for t, n, mae, base in live],
        "config": _configs(),
    }


def _configs() -> list[dict]:
    with SessionLocal() as s:
        return [
            {"target": c.target, "params": c.params, "bias_correction": c.bias_correction, "note": c.note,
             "locked_params": c.locked_params, "pinned_version": c.pinned_version,
             "updated_at": c.updated_at.isoformat() if c.updated_at else None}
            for c in s.scalars(select(ModelConfig))
        ]


# ---------------------------------------------------------------- accuracy tracking


@app.get("/api/evaluation")
def evaluation(start: date | None = None, end: date | None = None):
    """Daily scorecards (one row per date x stat) plus totals weighted by number of players."""
    q = select(DailyEvaluation).order_by(DailyEvaluation.game_date)
    if start:
        q = q.where(DailyEvaluation.game_date >= start)
    if end:
        q = q.where(DailyEvaluation.game_date <= end)
    with SessionLocal() as s:
        rows = s.scalars(q).all()
    days = [
        {"date": r.game_date.isoformat(), "target": r.target, "model_version": r.model_version, "n": r.n_players,
         "mae": r.mae, "rmse": r.rmse, "bias": r.bias, "baseline_mae": r.baseline_mae, "beat_baseline_pct": r.beat_baseline_pct,
         "close_threshold": r.close_threshold, "within_close_pct": r.within_close_pct, "within_wide_pct": r.within_wide_pct,
         "interval_coverage": r.interval_coverage, "segments": r.segments,
         "kind": "backtest" if r.model_version.startswith(BACKTEST_PREFIX) else "live"}
        for r in rows
    ]
    # Live and backtest results are summarized separately so season totals never mix the two.
    totals: dict[str, dict] = {"live": {}, "backtest": {}}
    if days:
        df = pd.DataFrame(days)
        for (kind, target), g in df.groupby(["kind", "target"]):
            w = g["n"]
            avg = lambda col: float((g[col] * w).sum() / w.sum()) if g[col].notna().all() else None  # noqa: E731
            totals[kind][target] = {"days": len(g), "n": int(w.sum()), **{c: avg(c) for c in
                                    ("mae", "bias", "baseline_mae", "beat_baseline_pct", "within_close_pct", "within_wide_pct", "interval_coverage")},
                                    "close_threshold": float(g["close_threshold"].iat[0])}
    return {"days": days, "totals": totals}


def _graded(on: date | None = None):
    q = (
        select(Prediction.game_date, Prediction.player_id, Player.name, Team.abbr, Prediction.target, Prediction.predicted,
               Prediction.p10, Prediction.p90, Prediction.baseline, Prediction.actual, Prediction.model_version)
        .join(Player, Player.id == Prediction.player_id, isouter=True)
        .join(Team, Team.id == Player.team_id, isouter=True)
        .where(Prediction.actual.is_not(None))
        .order_by(Prediction.game_date, Prediction.player_id)
    )
    if on:
        q = q.where(Prediction.game_date == on)
    with SessionLocal() as s:
        return s.execute(q).all()


@app.get("/api/evaluation/{on}")
def evaluation_day(on: date):
    """Every player's prediction vs. actual for one date."""
    players: dict[int, dict] = {}
    for r in _graded(on):
        p = players.setdefault(r.player_id, {"player_id": r.player_id, "name": r.name, "team": r.abbr})
        p[r.target] = {"predicted": round(r.predicted, 1), "actual": r.actual, "error": round(r.predicted - r.actual, 1),
                       "p10": round(r.p10, 1), "p90": round(r.p90, 1), "baseline": None if r.baseline is None else round(r.baseline, 1)}
    return sorted(players.values(), key=lambda p: abs(p.get("pts", {}).get("error", 0)))


@app.get("/api/evaluation-export.csv")
def evaluation_export():
    """Every graded prediction, for end-of-season review in a spreadsheet."""
    df = pd.DataFrame(_graded(), columns=["date", "player_id", "player", "team", "stat", "predicted", "p10", "p90",
                                          "l10_baseline", "actual", "model_version"])
    df["error"] = (df["predicted"] - df["actual"]).round(2)
    df["abs_error"] = df["error"].abs()
    df["in_range"] = (df["actual"] >= df["p10"]) & (df["actual"] <= df["p90"])
    return Response(df.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="prediction-accuracy.csv"'})


# ---------------------------------------------------------------- performance vs. DraftKings lines

# |prediction - line|, in the stat's own units. Most assist and rebound edges are under 2, so the low end is split finer.
EDGE_BUCKETS = [(0, 0.5, "Under 0.5"), (0.5, 1, "0.5 to 1"), (1, 2, "1 to 2"), (2, 3, "2 to 3"), (3, float("inf"), "3 or more")]
Z80 = 1.2816  # p10..p90 is an 80% range: +/- 1.2816 standard deviations
DEFAULT_ODDS = -110  # when a line was stored without prices
TOP_N = 5
TOP_STAT = "pts"  # the nightly top-5 picks are player points props
DECIDED = ("win", "loss", "push")
PICK_COLUMNS = ["date", "game_id", "player_id", "player", "team", "opp", "stat", "line", "open_line", "over_odds", "under_odds",
                "predicted", "p10", "p90", "edge", "pick", "odds", "odds_assumed", "prob", "market_prob", "ev", "actual", "result",
                "units", "open_pick", "clv", "top5", "confidence_rank", "top5_gap", "gap_rank", "model_version", "kind", "locked",
                "locked_gap"]


def _payout(odds: pd.Series) -> pd.Series:
    """Profit on a 1-unit stake at American odds: -110 pays 0.909, +120 pays 1.2."""
    return pd.Series(np.where(odds > 0, odds / 100, 100 / odds.abs()), index=odds.index)


def _implied(odds: pd.Series) -> pd.Series:
    return pd.Series(np.where(odds > 0, 100 / (odds + 100), -odds / (-odds + 100)), index=odds.index)


RAW_COLUMNS = ["date", "game_id", "player_id", "player", "team_id", "team", "home", "away", "home_team_id", "status", "stat", "line",
               "open_line", "over_odds", "under_odds", "predicted", "p10", "p90", "actual", "model_version"]


def _load(source, phase: str | None = None, on: date | None = None, kind: str | None = None,
          dates: list[date] | None = None) -> pd.DataFrame:
    """Prediction + line rows, for one date (`on`), some dates (`dates`) or all of them. `source` is PlayerProp (the
    current/closing lines with the stored predictions) or PickSnapshot (both frozen before tip-off, for one `phase`)."""
    team, home, away = aliased(Team), aliased(Team), aliased(Team)
    keys = and_(source.player_id == Prediction.player_id, source.game_id == Prediction.game_id, source.target == Prediction.target)
    vals = Prediction if source is PlayerProp else source  # snapshots carry their own frozen prediction
    q = (
        select(Prediction.game_date, Prediction.game_id, Prediction.player_id, Player.name, Player.team_id, team.abbr, home.abbr, away.abbr,
               Game.home_team_id, Game.status, Prediction.target, source.line, source.open_line, source.over_odds,
               source.under_odds, vals.predicted, vals.p10, vals.p90, Prediction.actual, vals.model_version)
        .join(source, keys)
        .join(Game, Game.id == Prediction.game_id)
        .join(home, home.id == Game.home_team_id, isouter=True)
        .join(away, away.id == Game.away_team_id, isouter=True)
        .join(Player, Player.id == Prediction.player_id, isouter=True)
        .join(team, team.id == Player.team_id, isouter=True)
    )
    if phase is not None:
        q = q.where(source.phase == phase)
    if on is not None:
        q = q.where(Prediction.game_date == on)
    if dates is not None:
        q = q.where(Prediction.game_date.in_(dates))
    if kind is not None:
        q = q.where(_kind_filter(kind, vals.model_version))
    with SessionLocal() as s:
        df = pd.DataFrame(s.execute(q).all(), columns=RAW_COLUMNS)
    # A column that's empty for every row read (tonight's results, say) would otherwise come back as objects.
    return df.astype({c: float for c in ("line", "open_line", "over_odds", "under_odds", "predicted", "p10", "p90", "actual")})


def _grade(df: pd.DataFrame) -> pd.DataFrame:
    """Pick, confidence, price, EV, result, units and CLV for each row (see _picks)."""
    df = df.copy()
    df["opp"] = np.where(df["team_id"] == df["home_team_id"], df["away"], df["home"])
    df["predicted"] = df["predicted"].round(1)  # pick off the shown prediction so the table can be checked by eye
    df["edge"] = (df["predicted"] - df["line"]).round(1)
    over = df["edge"] > 0
    df["pick"] = np.select([over, df["edge"] < 0], ["over", "under"], None)

    sigma = ((df["p90"] - df["p10"]) / (2 * Z80)).clip(lower=0.5)
    p_over = 1 - ndtr((np.floor(df["line"]) + 0.5 - df["predicted"]) / sigma)  # finishes at floor(line)+1 or more
    p_under = ndtr((np.ceil(df["line"]) - 0.5 - df["predicted"]) / sigma)  # finishes at ceil(line)-1 or less
    df["prob"] = np.where(df["pick"].isna(), np.nan, np.where(over, p_over, p_under))
    p_loss = np.where(over, p_under, p_over)
    pick_odds = pd.Series(np.where(over, df["over_odds"], df["under_odds"]), index=df.index, dtype="float")
    df["odds_assumed"] = pick_odds.isna() & df["pick"].notna()
    df["odds"] = pick_odds.fillna(DEFAULT_ODDS)
    pay = _payout(df["odds"])
    df["ev"] = np.where(df["pick"].isna(), np.nan, df["prob"] * pay - p_loss)
    other = pd.Series(np.where(over, df["under_odds"], df["over_odds"]), index=df.index, dtype="float")
    df["market_prob"] = _implied(pick_odds) / (_implied(pick_odds) + _implied(other))  # NaN without both prices

    final = df["status"] == "final"
    over_hit, under_hit = df["actual"] > df["line"], df["actual"] < df["line"]
    df["result"] = np.select(
        [~final, df["actual"].isna(), df["pick"].isna(), df["actual"] == df["line"],
         ((df["pick"] == "over") & over_hit) | ((df["pick"] == "under") & under_hit)],
        ["pending", "void", "no pick", "push", "win"], "loss")
    df["units"] = np.select([df["result"] == "win", df["result"] == "loss"], [pay, -1.0], 0.0)
    df.loc[~df["result"].isin(DECIDED), "units"] = np.nan

    # Closing line value: the side the model takes against the opening line, and how far the line then moved
    # toward it by tip-off (positive = the market moved the model's way, the best early sign of a real edge).
    open_edge = df["predicted"] - df["open_line"]
    df["open_pick"] = np.select([open_edge > 0, open_edge < 0], ["over", "under"], None)
    move = df["line"] - df["open_line"]
    df["clv"] = np.where(df["open_pick"] == "over", move, np.where(df["open_pick"] == "under", -move, np.nan))

    df["kind"] = np.where(df["model_version"].str.startswith(BACKTEST_PREFIX), "backtest", "live")
    df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    for c in ("prob", "ev", "market_prob", "units", "clv"):
        df[c] = df[c].round(4)
    return df


def _rank(df: pd.DataFrame, locks: top5.Locks | None = None) -> pd.DataFrame:
    """Each night's top 5 player-points picks, by confidence and by biggest gap from the line (confidence breaks ties).
    With `locks` (the final picks), nights whose early games have tipped keep the picks settled then (app.ml.top5)."""
    df = df.copy()
    points = df["pick"].notna() & (df["stat"] == TOP_STAT)
    df["confidence_rank"] = df[points].groupby(["kind", "date"])["prob"].rank(ascending=False, method="first")
    df["top5"] = df["confidence_rank"] <= TOP_N
    gap_key = df["edge"].abs() + df["prob"].fillna(0) / 1000
    df["gap_rank"] = gap_key[points].groupby([df["kind"], df["date"]]).rank(ascending=False, method="first")
    df["top5_gap"] = df["gap_rank"] <= TOP_N
    return top5.apply(df, locks, TOP_N) if locks and locks.games else df


# The grading below reads every prediction, line and snapshot and takes a couple of seconds, but the inputs only
# change when the daily / evening jobs write. So results are cached against a cheap fingerprint of those tables and
# recomputed only when it changes (or after DATA_TTL_S, as a backstop for writes the fingerprint can't see).
# Every rebuild re-reads those tables from Supabase, and that egress is what the free plan limits, so the backstop is
# long and live and backtest rows are cached separately: backtest rows never change once written, so a new live
# prediction or line doesn't re-download the ~10k backtest predictions. Live rows are cached per game date (see
# _live_by_date), so a refresh that touches tonight's games only re-downloads tonight's rows, not the whole season's.
DATA_TTL_S = 24 * 3600
LIVE, BACKTEST = 0, 1  # parts of _fingerprint()
KINDS = ("live", "backtest")
_data_cache: dict[tuple, tuple[float, tuple, object]] = {}
_data_locks: dict[tuple, Lock] = {}
_data_locks_guard = Lock()


def _is_backtest(col=Prediction.model_version):
    return col.startswith(BACKTEST_PREFIX, autoescape=True)


def _kind_filter(kind: str | None, col=Prediction.model_version):
    return true() if kind is None else (_is_backtest(col) if kind == "backtest" else ~_is_backtest(col))


# A job run writes predictions, lines, snapshots and the top 5 log one after another over a few minutes, and every
# change used to trigger its own rebuild (each one re-reading the live rows). So a new fingerprint is only acted on
# once it has held still for FP_SETTLE_S, or has been pending for FP_MAX_PENDING_S if writes keep coming.
FP_SETTLE_S = 180
FP_MAX_PENDING_S = 900
_fp_state: dict = {"current": None, "pending": None, "pending_since": 0.0, "seen_since": 0.0}
_fp_lock = Lock()


def _fingerprint() -> tuple:
    """The data fingerprint the caches key on: _read_fingerprint(), settled (see FP_SETTLE_S)."""
    new, now = _read_fingerprint(), time.monotonic()
    with _fp_lock:
        st = _fp_state
        if st["current"] is None or new == st["current"]:
            st["current"], st["pending"] = new, None
        elif new != st["pending"]:  # another write: wait for it to settle
            if st["pending"] is None:
                st["pending_since"] = now
            st["pending"], st["seen_since"] = new, now
        if st["pending"] is not None and (now - st["seen_since"] >= FP_SETTLE_S or now - st["pending_since"] >= FP_MAX_PENDING_S):
            st["current"], st["pending"] = st["pending"], None
        return st["current"]


FINGERPRINT_TABLES = (Prediction, PlayerProp, PickSnapshot, Game, LockedGame, Top5Lock, Top5Seen)


def _read_fingerprint() -> tuple:
    """Changes whenever a job adds or re-predicts predictions, fills actuals, finishes games, or stores lines / pick
    snapshots. Counts and value sums rather than timestamps, because the jobs upsert and an upsert doesn't touch
    updated_at.

    Returns (live part, backtest part): data that only live views read goes in the live part, the backtest
    predictions in the backtest part, so caches of backtest rows survive the evening's live writes."""
    return _gated("data", FINGERPRINT_TABLES, _read_data_fingerprint)


def _read_data_fingerprint(s) -> tuple:
    """One round trip, each table scanned once."""
    bt = _is_backtest()
    pred = lambda w: [func.count().filter(w), func.sum(Prediction.predicted).filter(w), func.sum(Prediction.actual).filter(w)]
    parts = [
        select(*pred(~bt), *pred(bt)).select_from(Prediction),
        select(func.count(), func.sum(PlayerProp.line), func.sum(PlayerProp.over_odds), func.sum(PlayerProp.under_odds)).select_from(PlayerProp),
        select(func.count(), func.sum(PickSnapshot.line), func.sum(PickSnapshot.predicted)).select_from(PickSnapshot),
        select(func.count()).select_from(Game).where(Game.status == "final"),
        select(func.count()).select_from(LockedGame),  # top 5 settled
        select(func.count()).select_from(Top5Lock),
        select(func.count(), func.max(Top5Seen.last_seen_at)).select_from(Top5Seen),  # top 5 log
    ]
    row = _one_row(s, parts)
    live, backtest = row[:3], row[3:6]
    return live + row[6:], backtest


def _cached(key: tuple, compute, fp: tuple | None = None, part: int | None = None):
    """compute(), reused while the data fingerprint (or just its `part`, LIVE / BACKTEST) is unchanged. One
    computation per key at a time."""
    with _data_locks_guard:
        lock = _data_locks.setdefault(key, Lock())
    fp = _fingerprint() if fp is None else fp
    fp = fp if part is None else fp[part]
    with lock:
        hit = _data_cache.get(key)
        if hit and hit[1] == fp and time.monotonic() - hit[0] < DATA_TTL_S:
            return hit[2]
        value = compute()
        _data_cache[key] = (time.monotonic(), fp, value)
        return value


def _live_marks() -> dict[date, tuple]:
    """A small per-date fingerprint of everything the live views read: a date's rows are only downloaded again when its
    mark changes. The sums run in the database, so this sends one short row per date.

    The roster checksum is part of every mark because a pick shows the player's current team: a trade reloads all dates."""
    live = ~_is_backtest()
    pred = (select(Prediction.game_date.label("d"), func.count(), func.sum(Prediction.predicted), func.sum(Prediction.p10),
                   func.sum(Prediction.p90), func.count(Prediction.actual), func.sum(Prediction.actual))
            .where(live).group_by(Prediction.game_date))
    prop = (select(Game.date.label("d"), func.count(), func.sum(PlayerProp.line), func.sum(PlayerProp.open_line),
                   func.sum(PlayerProp.over_odds), func.sum(PlayerProp.under_odds))
            .join(Game, Game.id == PlayerProp.game_id).group_by(Game.date))
    snap = (select(PickSnapshot.game_date.label("d"), PickSnapshot.phase, func.count(), func.sum(PickSnapshot.line),
                   func.sum(PickSnapshot.open_line), func.sum(PickSnapshot.over_odds), func.sum(PickSnapshot.under_odds),
                   func.sum(PickSnapshot.predicted), func.sum(PickSnapshot.p10), func.sum(PickSnapshot.p90))
            .group_by(PickSnapshot.game_date, PickSnapshot.phase).order_by(PickSnapshot.game_date, PickSnapshot.phase))
    final = select(Game.date.label("d"), func.count()).where(Game.status == "final").group_by(Game.date)
    with SessionLocal() as s:
        marks = {r[0]: [tuple(r[1:])] for r in s.execute(pred)}
        if not marks:
            return {}
        since = min(marks)
        box = (select(Game.date.label("d"), func.count(), func.sum(PlayerGameStat.pts), func.sum(PlayerGameStat.reb),
                      func.sum(PlayerGameStat.ast))
               .join(Game, Game.id == PlayerGameStat.game_id).group_by(Game.date))
        for tag, q in (("prop", prop.where(Game.date >= since)), ("snap", snap), ("final", final.where(Game.date >= since)),
                       ("box", box.where(Game.date >= since))):
            for r in s.execute(q):
                if r[0] in marks:
                    marks[r[0]].append((tag, *r[1:]))
        roster = tuple(s.execute(select(func.count(), func.sum(cast(Player.id, BigInteger) * func.coalesce(Player.team_id, 0)))
                                 .select_from(Player)).one())
    # Rounded: a float sum's last digits depend on the order the rows are read in.
    tidy = lambda t: tuple(round(x, 3) if isinstance(x, float) else x for x in t)
    return {d: (roster, *map(tidy, parts)) for d, parts in marks.items()}


_live_rows: dict[str, dict[date, tuple[tuple, float, pd.DataFrame]]] = {}


def _live_by_date(name: str, load, fp: tuple) -> pd.DataFrame:
    """Live rows for every date, from memory where the date's mark is unchanged; load(dates) reads the rest. `load`
    returns a frame with a "date" column. Called under _cached's per-key lock, so one load per name at a time."""
    # Marks are read before the rows: a write in between makes the rows newer than their mark, so they're only read again.
    marks = _cached(("live-marks",), _live_marks, fp, LIVE)
    held, now = _live_rows.setdefault(name, {}), time.monotonic()
    for d in set(held) - set(marks):
        del held[d]
    stale = sorted(d for d, mark in marks.items() if d not in held or held[d][0] != mark or now - held[d][1] >= DATA_TTL_S)
    if stale:
        df = load(stale)
        by_date = dict(list(df.groupby(pd.to_datetime(df["date"]).dt.date))) if not df.empty else {}
        for d in stale:
            held[d] = (marks[d], now, by_date.get(d, df.iloc[0:0]))
        log.info("%s: read %d rows for %d of %d dates", name, len(df), len(stale), len(marks))
    parts = [held[d][2] for d in sorted(held)]
    full = [p for p in parts if not p.empty] or parts[:1]
    return pd.concat(full, ignore_index=True) if full else load([])


def _picks(fp: tuple | None = None) -> pd.DataFrame:
    fp = _fingerprint() if fp is None else fp
    parts = [_cached(("picks", kind), lambda k=kind: _compute_picks(k, fp), fp, part) for part, kind in enumerate(KINDS)]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=PICK_COLUMNS)
    return pd.concat(parts, ignore_index=True).sort_values(["date", "player", "stat"]).reset_index(drop=True)


def _compute_picks(kind: str, fp: tuple) -> pd.DataFrame:
    """Every prediction that has a DraftKings line, graded against the stored (latest / closing) line.

    - Pick: "over" when the prediction is above the line, "under" when below (no pick when exactly on it).
    - Result: win when the player finishes on the picked side, push on the line, void if he didn't play (the book
      refunds it), pending until the game is final.
    - Confidence (prob): the model's chance the pick wins, treating the outcome as normal around the prediction with
      the spread of its calibrated 80% range (p10..p90), with a continuity correction because stats are whole numbers.
    - Units: 1 unit risked per pick at the DraftKings price for that side. EV: the model's expected units per pick,
      prob x payout - P(loss). Market prob: the book's no-vig chance for the same side.
    """
    rows = (_load(PlayerProp, kind=kind) if kind == "backtest" else
            _live_by_date("picks", lambda dates: _load(PlayerProp, kind="live", dates=dates), fp))
    if rows.empty:
        return pd.DataFrame(columns=PICK_COLUMNS)
    df = _grade(rows)
    for col in ("top5", "top5_gap", "locked", "locked_gap"):
        df[col] = False
    df["confidence_rank"] = df["gap_rank"] = np.nan
    return df[PICK_COLUMNS].sort_values(["date", "player", "stat"]).reset_index(drop=True)


PHASES = ("morning", "final")
# Only the after-injury view has a page now; the morning view is still served on request but not kept warm.
WARM_PHASES = ("final",)


def _snapshots(phase: str, fp: tuple) -> pd.DataFrame:
    """Graded pre-tip-off snapshots for one phase (live only), shared by every view that needs them."""
    def compute():
        snap = _live_by_date(f"snapshots-{phase}", lambda dates: _load(PickSnapshot, phase, kind="live", dates=dates), fp)
        return _grade(snap) if not snap.empty else snap
    return _cached(("snapshots", phase), compute, fp, LIVE)


def _view(allp: pd.DataFrame, kind: str, phase: str, fp: tuple | None = None) -> pd.DataFrame:
    """The picks a Performance page grades, with each night's top 5 ranked.

    Live nights: only picks frozen before tip-off (pick_snapshots) for the page's phase: "morning" (the morning run,
    before the injury updates) or "final" (the last injury update before each game's tip-off). Nothing about them changes
    once games start, and lines first seen after the games never count. On the final page a night's top 5 is settled
    game by game as they tip off (app.ml.top5), so a later game can't push out a pick that was in it at tip-off. Backtest nights are historical and graded on the
    stored lines (the same on both pages).
    """
    if kind == "backtest":
        df = allp[allp["kind"] == "backtest"]
    else:
        snap = _snapshots(phase, _fingerprint() if fp is None else fp)
        df = snap if not snap.empty else allp.iloc[0:0]
        df = df[df["kind"] == "live"]
    if df.empty:
        return pd.DataFrame(columns=PICK_COLUMNS)
    locks = top5.load() if kind == "live" and phase == "final" else None
    return _with_locks(_rank(df, locks), locks)[PICK_COLUMNS].sort_values(["date", "player", "stat"]).reset_index(drop=True)


def _with_locks(df: pd.DataFrame, locks: top5.Locks | None) -> pd.DataFrame:
    """locked / locked_gap: the pick's top-5 slot (by confidence / by gap) is settled and can't change any more
    (app.ml.top5). A top-5 pick that isn't locked is provisional."""
    df = df.copy()
    for col, method in (("locked", "confidence"), ("locked_gap", "gap")):
        df[col] = [bool(locks) and (d, method, p, g, s) in locks.picks
                   for d, p, g, s in zip(df["date"], df["player_id"], df["game_id"], df["stat"])]
    return df


def _record(g: pd.DataFrame) -> dict:
    """Win-loss record, units won at the DraftKings price, and expected units (the model's EV) for decided picks."""
    g = g[g["result"].isin(DECIDED)]
    w, l, p = (int((g["result"] == r).sum()) for r in DECIDED)
    n = w + l + p
    units, ev = float(g["units"].sum()), float(g["ev"].sum())
    return {"wins": w, "losses": l, "pushes": p, "picks": n, "win_pct": w / (w + l) if w + l else None,
            "units": round(units, 2), "roi": units / n if n else None, "expected_units": round(ev, 2),
            "avg_prob": float(g["prob"].mean()) if n else None, "odds_assumed": int(g["odds_assumed"].sum()), **_clv(g)}


def _clv(g: pd.DataFrame) -> dict:
    """How the line moved after opening, measured from the side the model took against the opening line."""
    c = g["clv"].dropna()
    return {"clv_n": len(c), "clv_avg": float(c.mean()) if len(c) else None,
            "clv_toward": float((c > 0).mean()) if len(c) else None, "clv_away": float((c < 0).mean()) if len(c) else None}


def _running(g: pd.DataFrame, by_stat: bool) -> list[dict]:
    out, cum = [], {}
    for d, day_df in g[g["result"].isin(DECIDED)].groupby("date"):
        groups = [("all", day_df), *day_df.groupby("stat")] if by_stat else [("all", day_df)]
        for stat, gs in groups:
            day = _record(gs)
            c = cum.setdefault(stat, {"wins": 0, "losses": 0, "pushes": 0, "units": 0.0, "expected_units": 0.0})
            for k in c:
                c[k] += day[k]
            out.append({"date": d, "stat": stat, "day_wins": day["wins"], "day_losses": day["losses"], "day_pushes": day["pushes"],
                        "day_units": day["units"], "wins": c["wins"], "losses": c["losses"], "pushes": c["pushes"],
                        "units": round(c["units"], 2), "expected_units": round(c["expected_units"], 2),
                        "win_pct": c["wins"] / (c["wins"] + c["losses"]) if c["wins"] + c["losses"] else None})
    return out


def _top_inputs(kind: str, fp: tuple | None = None) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """The predictions (with the model's rank each night) and box scores _top_performers needs for one kind. Read once
    per data change and shared by both phases, since this reads every prediction of that kind."""
    fp = _fingerprint() if fp is None else fp
    part = BACKTEST if kind == "backtest" else LIVE
    return _cached(("top-inputs", kind), lambda: _load_top_inputs(kind, fp), fp, part)


def _load_top_inputs(kind: str, fp: tuple) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    if kind == "backtest":
        preds = _load_ranked(kind)
        box = _load_box(sorted(set(preds["date"])))
    else:
        preds = _live_by_date("ranked", lambda dates: _load_ranked(kind, dates), fp)
        box = _live_by_date("box", _load_box, fp)
    if preds.empty:
        return None
    preds["model_rank"] = preds.groupby(["date", "stat"])["predicted"].rank(ascending=False, method="min").astype(int)
    return preds, box


def _load_ranked(kind: str, dates: list[date] | None = None) -> pd.DataFrame:
    q = select(Prediction.game_date, Prediction.player_id, Prediction.game_id, Prediction.target, Prediction.predicted).where(_kind_filter(kind))
    if dates is not None:
        q = q.where(Prediction.game_date.in_(dates))
    with SessionLocal() as s:
        return pd.DataFrame(s.execute(q).all(), columns=["date", "player_id", "game_id", "stat", "predicted"])


def _load_box(dates: list[date]) -> pd.DataFrame:
    with SessionLocal() as s:
        return pd.DataFrame(s.execute(
            select(Game.date, PlayerGameStat.player_id, PlayerGameStat.game_id, Player.name, Team.abbr, PlayerGameStat.pts, PlayerGameStat.reb,
                   PlayerGameStat.ast)
            .join(Game, Game.id == PlayerGameStat.game_id).join(Player, Player.id == PlayerGameStat.player_id, isouter=True)
            .join(Team, Team.id == PlayerGameStat.team_id, isouter=True).where(Game.date.in_(dates))
        ).all(), columns=["date", "player_id", "game_id", "player", "team", "pts", "reb", "ast"])


def _top_performers(kind: str, picks: pd.DataFrame, fp: tuple | None = None) -> list[dict]:
    """Each night's top 5 by actual points / rebounds / assists, with what the model predicted and where it ranked them."""
    inputs = _top_inputs(kind, fp)
    if inputs is None:
        return []
    preds, box = inputs
    keys = ["player_id", "game_id", "stat"]
    top = (box.melt(id_vars=["date", "player_id", "game_id", "player", "team"], value_vars=["pts", "reb", "ast"],
                    var_name="stat", value_name="actual")
           .sort_values(["date", "stat", "actual", "player"], ascending=[True, True, False, True]))
    top["rank"] = top.groupby(["date", "stat"]).cumcount() + 1
    top = top[top["rank"] <= 5]
    top = top.merge(preds[keys + ["predicted", "model_rank"]].drop_duplicates(keys), on=keys, how="left")
    top = top.merge(picks[keys + ["line", "pick", "result"]].drop_duplicates(keys), on=keys, how="left")
    return [{
        "date": str(r.date), "stat": r.stat, "rank": int(r.rank), "player_id": int(r.player_id), "player": r.player,
        "team": r.team, "actual": int(r.actual),
        "predicted": None if pd.isna(r.predicted) else round(float(r.predicted), 1),
        "model_rank": None if pd.isna(r.model_rank) else int(r.model_rank),
        "line": None if pd.isna(r.line) else float(r.line),
        "pick": None if pd.isna(r.pick) else r.pick, "result": None if pd.isna(r.result) else r.result,
    } for r in top.itertuples()]


def _json_rows(df: pd.DataFrame) -> list[dict]:
    return df.astype(object).where(df.notna(), None).to_dict("records")


@app.get("/api/performance")
def performance(request: Request, kind: str = Query("live", pattern="^(live|backtest)$"),
                phase: str = Query("final", pattern="^(morning|final)$")):
    """Over/under record, units and EV of the model's picks against DraftKings player props: all picks, each night's
    top 5 player-points picks (by biggest gap from the line and by confidence), and each night's top 5 performers."""
    key = ("performance", kind, phase)
    hit = _data_cache.get(key)  # kept fresh by _refresh_loop, so a visitor never waits on a rebuild
    raw, packed = hit[2] if hit else _cached(key, lambda: _encode(_performance(kind, phase)))
    if "gzip" in request.headers.get("accept-encoding", ""):
        return Response(packed, media_type="application/json", headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
    return Response(raw, media_type="application/json", headers={"Vary": "Accept-Encoding"})


def _encode(payload: dict) -> tuple[bytes, bytes]:
    """The response body, encoded and gzipped once per data change instead of on every request (it's several MB)."""
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    return raw, gzip.compress(raw, compresslevel=6)


REFRESH_EVERY_S = 60


def _refresh_performance():
    """Rebuild any Performance view whose data changed (or that is older than DATA_TTL_S). Visitors keep getting the
    previous copy until the new one is ready."""
    fp = _fingerprint()
    for phase in WARM_PHASES:
        for kind in ("live", "backtest"):
            _cached(("performance", kind, phase), lambda k=kind, p=phase: _encode(_performance(k, p, fp)), fp)


def _refresh_loop():
    """Fill the Performance cache at startup, then check for new data from the daily / 6pm jobs every minute."""
    while True:
        try:
            _refresh_performance()
        except Exception:  # a failed refresh only means a slower or older page, never a wrong one
            log.exception("refreshing the performance cache failed")
        time.sleep(REFRESH_EVERY_S)


def _performance(kind: str, phase: str, fp: tuple | None = None) -> dict:
    fp = _fingerprint() if fp is None else fp
    allp = _picks(fp)
    views = {k: _view(allp, k, phase, fp) for k in KINDS}
    available = {k: int(v["result"].isin(DECIDED).sum()) for k, v in views.items()}
    df = views[kind]
    decided = df[df["result"].isin(DECIDED)]

    by_edge = _by_edge(decided)
    prob = decided["prob"]
    by_confidence = [{"label": label, **_record(decided[(prob >= lo) & (prob < hi)])}
                     for lo, hi, label in [(0, 0.55, "Under 55%"), (0.55, 0.6, "55–60%"), (0.6, 0.65, "60–65%"), (0.65, 0.7, "65–70%"),
                                           (0.7, 1.01, "70%+")]]
    top = _top_performers(kind, df, fp)
    top_df = pd.DataFrame(top)
    top_summary = None
    if not top_df.empty:
        nights = top_df.groupby(["date", "stat"])["model_rank"].apply(lambda r: int((r <= 5).sum()))
        top_summary = {
            "nights": int(top_df["date"].nunique()),
            "in_model_top5": {stat: float(v.mean()) for stat, v in nights.groupby(level="stat")},
            "record": {stat: _record_simple(g) for stat, g in [("all", top_df), *top_df.groupby("stat")]},
        }
    return _json_safe({
        "kind": kind,
        "available": available,
        "totals": {stat: _record(g) for stat, g in [("all", decided), *decided.groupby("stat")]},
        "no_pick": int((df["result"] == "no pick").sum()),
        "void": int((df["result"] == "void").sum()),
        "running": _running(decided, by_stat=True),
        "by_edge": by_edge,
        "by_confidence": by_confidence,
        "phase": phase,
        "top5": {name: _strategy(df, flag, rank) for name, flag, rank in
                 (("gap", "top5_gap", "gap_rank"), ("confidence", "top5", "confidence_rank"))},
        "top_performers": top,
        "top5_seen": _top5_seen(df, fp) if kind == "live" and phase == "final" else {m: [] for m in top5.METHODS},
        "top_summary": top_summary,
        "picks": _json_rows(df[df["result"] != "pending"]),
    })


SEEN_COLUMNS = ["date", "game_id", "player_id", "player", "team", "opp", "stat", "pick", "line", "odds", "prob", "predicted",
                "first_seen_at", "last_seen_at", "best_rank", "in_top5", "locked", "actual", "result", "units"]


def _top5_seen(view: pd.DataFrame, fp: tuple | None = None) -> dict:
    """Everyone who was in each night's top 5 at some point (top5_seen), graded at the line they were first shown at:
    what a bet placed then got. `in_top5` says whether they're in it now, `locked` whether that's settled."""
    seen = _cached(("top5_seen",), _load_seen, fp, LIVE)
    out = {}
    for method, (flag, _) in top5.METHODS.items():
        g = seen[seen["method"] == method]
        if g.empty:
            out[method] = []
            continue
        lock_col = "locked" if method == "confidence" else "locked_gap"
        now = view[["date", "player_id", "game_id", "stat", "player", "team", "opp", "actual", "result", flag, lock_col]].rename(
            columns={"result": "now_result", flag: "in_top5", lock_col: "locked"})
        g = g.merge(now, on=["date", "player_id", "game_id", "stat"], how="left")
        g["in_top5"] = g["in_top5"].fillna(False).astype(bool)
        g["locked"] = g["locked"].fillna(False).astype(bool)
        over_hit, under_hit = g["actual"] > g["line"], g["actual"] < g["line"]
        g["result"] = np.select(
            [g["now_result"].isin(["pending"]) | g["now_result"].isna(), g["now_result"] == "void", g["actual"] == g["line"],
             ((g["pick"] == "over") & over_hit) | ((g["pick"] == "under") & under_hit)],
            ["pending", "void", "push", "win"], "loss")
        pay = _payout(g["odds"].fillna(DEFAULT_ODDS))
        g["units"] = np.select([g["result"] == "win", g["result"] == "loss"], [pay, -1.0], np.nan)
        g["units"] = g["units"].round(4)
        out[method] = _json_rows(g.sort_values(["date", "first_seen_at", "best_rank"], ascending=[False, True, True])[SEEN_COLUMNS])
    return out


def _load_seen() -> pd.DataFrame:
    with SessionLocal() as s:
        rows = s.execute(select(Top5Seen)).scalars().all()
    df = pd.DataFrame([{
        "date": r.game_date.isoformat(), "method": r.method, "player_id": r.player_id, "game_id": r.game_id, "stat": r.target,
        "pick": r.pick, "line": r.line, "odds": r.odds, "prob": r.prob, "predicted": r.predicted, "best_rank": r.best_rank,
        "first_seen_at": r.first_seen_at.isoformat() + "Z", "last_seen_at": r.last_seen_at.isoformat() + "Z",
    } for r in rows], columns=["date", "method", "player_id", "game_id", "stat", "pick", "line", "odds", "prob", "predicted",
                               "best_rank", "first_seen_at", "last_seen_at"])
    return df


def _json_safe(v):
    """NaN/inf aren't valid JSON (the response would fail to serialize): turn them into null, everywhere, and numpy
    scalars into plain Python numbers."""
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def _strategy(df: pd.DataFrame, flag: str, rank: str) -> dict:
    """One way of picking each night's top 5: its record, night-by-night tally and the picks themselves."""
    picked = df[df[flag].fillna(False).astype(bool)].copy()
    picked["rank"] = picked[rank]
    return {"totals": _record(picked), "running": _running(picked, by_stat=False),
            "picks": _json_rows(picked.sort_values(["date", "rank"], ascending=[False, True]))}


def _by_edge(decided: pd.DataFrame) -> list[dict]:
    """Record for each edge bucket (how far the prediction was from the line), for all props and for each stat."""
    abs_edge = decided["edge"].abs()
    out = []
    for lo, hi, label in EDGE_BUCKETS:
        g = decided[(abs_edge >= lo) & (abs_edge < hi)]
        out.append({"label": label, "min": lo,
                    "stats": {stat: _record(g if stat == "all" else g[g["stat"] == stat]) for stat in ("all", *STAT_TARGETS)}})
    return out


def _record_simple(g: pd.DataFrame) -> dict:
    w, l, p = (int((g["result"] == r).sum()) for r in DECIDED)
    return {"wins": w, "losses": l, "pushes": p, "picks": w + l + p, "win_pct": w / (w + l) if w + l else None}


@app.get("/api/accuracy-vs-line")
def evaluation_vs_line():
    """Accuracy on the players DraftKings posts a line for: the model's average miss next to the line's own average
    miss, per stat, overall and by date (live and backtest separately)."""
    df = _picks()
    df = df[~df["result"].isin(["pending", "void"]) & df["actual"].notna()].copy()
    df["model_err"] = (df["predicted"] - df["actual"]).abs()
    df["line_err"] = (df["line"] - df["actual"]).abs()

    def summary(g: pd.DataFrame) -> dict:
        n = len(g)
        return {"n": n, "model_mae": float(g["model_err"].mean()), "line_mae": float(g["line_err"].mean()),
                "model_bias": float((g["predicted"] - g["actual"]).mean()), "line_bias": float((g["line"] - g["actual"]).mean()),
                "model_closer": float((g["model_err"] < g["line_err"]).mean()), "line_closer": float((g["line_err"] < g["model_err"]).mean())}

    totals = {k: {stat: summary(g) for stat, g in gk.groupby("stat")} for k, gk in df.groupby("kind")}
    days = [{"date": d, "stat": stat, "kind": k, **summary(g)} for (d, stat, k), g in df.groupby(["date", "stat", "kind"])]
    return _json_safe({"totals": totals, "days": days})


@app.get("/api/picks")
def top_picks(on: date | None = Query(None, alias="date"), n: int = Query(TOP_N, ge=1, le=20)):
    """Each stat's top picks for one date: the props where the stored pre-game prediction is furthest from the
    DraftKings line (confidence breaks ties), the same way the Performance page ranks its top 5."""
    on = on or today_et()
    df = _picks()
    df = df[(df["date"] == on.isoformat()) & df["pick"].notna() & (df["result"] != "void")]
    out = {}
    for stat in STAT_TARGETS:
        g = df[df["stat"] == stat]
        g = g.assign(gap=g["edge"].abs()).sort_values(["gap", "prob"], ascending=[False, False]).head(n)
        out[stat] = _json_rows(g.drop(columns="gap"))
    return _json_safe({"date": on.isoformat(), "picks": out})


@app.get("/api/performance-export.csv")
def performance_export():
    """Every over/under pick against the DraftKings line (live and backtest), with confidence, price, EV and units."""
    return Response(_picks().to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="over-under-picks.csv"'})
