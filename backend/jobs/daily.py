"""Daily pipeline. Run by Railway cron.

python -m jobs.daily            full run: ingest -> actuals -> evaluate yesterday -> self-tune + retrain -> predict today
python -m jobs.daily --refresh  injury update: refresh injuries + lines and re-predict today (no retrain)
python -m jobs.daily --refresh --before-tip 30
                                the same, but the full refresh only if a game tips off within 30 minutes, so a
                                frequent cron gives every game a final pick taken shortly before its own tip-off.
                                Ticks with no game about to tip run an early update instead: pull the injury report,
                                game lines and DraftKings props, re-predict only if the injury report changed, and
                                rebuild the provisional top 5, so picks show as soon as DraftKings posts lines.
                                Every --refresh tick also loads box scores for today's games that have finished
                                (ESPN), so their picks are graded the same evening instead of the next morning.
"""

import argparse
import logging
import sys
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, text

from app.clock import today_et
from app.config import CURRENT_SEASON
from app.db import engine
from app.features.build import load_frames
from app.ingest.load import (
    dates_missing_props, load_espn_logs, load_game_lines, load_injuries, load_player_props, load_players, load_schedule,
    load_season_logs,
)
from app.ingest import defense
from app.init_db import init_db
from app.ml import top5
from app.ml.evaluate import evaluate_pending, update_bias_corrections
from app.ml.predict import injury_report, predict_slate
from app.ml.shadow import weekly_decision
from app.ml.snapshots import snapshot_pregame
from app.ml.train import train_all
from app.models import Game, Prediction

log = logging.getLogger("daily")

RELOAD_DAYS = 3  # re-pull a few days back to pick up late stat corrections
GAP_FILL_DAYS = 14  # how far back to look for played games the stats.nba.com log left out

FILL_ACTUALS = text("""
UPDATE predictions SET actual = (
    SELECT CASE predictions.target WHEN 'pts' THEN s.pts WHEN 'reb' THEN s.reb ELSE s.ast END
    FROM player_game_stats s WHERE s.player_id = predictions.player_id AND s.game_id = predictions.game_id
)
WHERE actual IS NULL AND EXISTS (
    SELECT 1 FROM player_game_stats s WHERE s.player_id = predictions.player_id AND s.game_id = predictions.game_id
)
""")


def run(refresh_only: bool = False, started: set[str] = frozenset(), settle: set[str] = frozenset()) -> bool:
    """Returns False if the box-score download failed (everything else still runs). `started`: today's games that
    have already tipped off, whose stored predictions are left as they were. `settle`: games getting their last
    refresh before tip-off, whose top 5 picks are locked in after it (app.ml.top5)."""
    today = today_et()
    init_db()
    # stats.nba.com sometimes times out or blocks cloud IPs. Don't lose the whole day to it: still store injuries,
    # lines and props and predict today's slate with the current models, then report the failure. The evening refreshes
    # try the download again if last night's games are still missing.
    ingest_ok = True
    if not refresh_only or _missing_last_night(today):
        ingest_ok = _ingest(today)
        # Right away, so an evening refresh that picks up a late game grades its picks too (not void till morning).
        with engine.begin() as conn:
            log.info("filled actuals on %d predictions", conn.execute(FILL_ACTUALS).rowcount)

    if not refresh_only:
        # Defensive ratings (Basketball-Reference DBPM): today's snapshot, plus any past season not stored yet.
        # Only feeds the defender features, so a failure here never stops the run.
        try:
            for season, (n, unmatched) in defense.run(today).items():
                log.info("defender ratings %s: %d stored, %d unmatched %s", season, n, len(unmatched), unmatched[:10])
        except Exception:
            log.exception("defender ratings: failed, continuing without new ones")
        for e in evaluate_pending(today):
            log.info("eval %s %s: n=%d MAE %.2f bias %+.2f within %.0f: %.0f%%", e["game_date"], e["target"], e["n_players"],
                     e["mae"], e["bias"], e["close_threshold"], 100 * e["within_close_pct"])
        log.info("bias corrections: %s", update_bias_corrections(today))
        # Weekly shadow verdict (before retraining, so a switch applies to today's model).
        try:
            for note in weekly_decision(today):
                log.info("shadow test: %s", note)
        except Exception:
            log.exception("shadow test: weekly comparison failed")

    # ESPN sometimes answers with an empty body. Neither feed is worth losing the day's predictions over: the slate falls
    # back to the most recent injury report (INJURY_LOOKBACK_DAYS) and to whatever game lines are already stored.
    # Props only feed the picks, so a failure there shouldn't stop the retrain and today's predictions either. The
    # morning run retries the ESPN feeds for a few minutes (it failed outright on Dec 5-7); a refresh can't wait.
    pregame_games = _load_espn_feeds(today, refresh_only, retry_waits=() if refresh_only else ESPN_MORNING_RETRY_S)

    fr = load_frames()  # the whole box-score history: read it once per run (Supabase egress), not per step
    if not refresh_only and ingest_ok:  # no new box scores means nothing new to learn from
        for r in train_all(fr):
            log.info("%s: MAE %.2f vs baseline %.2f promoted=%s", r["target"], r["mae"], r["baseline_mae"], r["promoted"])

    slate = predict_slate(fr, today, persist=True, started=started)
    log.info("predicted %d players across %d games for %s (%d already started, left as stored)",
             len(slate["predictions"]), len(slate["games"]), today, len(started))

    # Freeze tonight's picks (line + prediction) for games that haven't started; the top 5 is ranked on these. Games
    # whose top 5 is already settled keep the snapshot it was settled on, so a locked pick keeps the line it showed.
    try:
        phases = ("final",) if refresh_only else ("morning", "final")
        frozen = pregame_games - top5.settled_games(today)
        log.info("pick snapshots (%s): %d frozen for %d games not yet started or settled", "/".join(phases),
                 snapshot_pregame(frozen, phases), len(frozen))
    except Exception:
        log.exception("pick snapshots: failed")
    try:
        if settle:
            n_games, n_picks = top5.settle(today, settle)
            log.info("top 5 settled at the last refresh: %d games, %d of their picks locked in", n_games, n_picks)
        log.info("top 5 log: %d picks on the board", top5.record_seen(today))
    except Exception:
        log.exception("top 5 settle / log: failed")
    return ingest_ok


ESPN_MORNING_RETRY_S = (60, 120, 240)  # the morning run's waits before trying failed ESPN feeds again (~7 min at most)


def _load_espn_feeds(today, refresh_only: bool, retry_waits=()) -> set[str]:
    """Today's injury report, game lines and DraftKings props from ESPN. Each feed that fails is tried again after each
    of `retry_waits` seconds; one that still fails is logged and skipped. Returns the ids of games with props that
    hadn't started."""
    # Today's lines before tip-off; on the morning run also yesterday's closing lines and any season dates still missing.
    prop_dates = [today] if refresh_only else sorted({today - timedelta(days=1), today, *dates_missing_props(CURRENT_SEASON, today)})
    pregame_games: set[str] = set()

    def injuries():
        n_inj, unmatched = load_injuries(today)
        log.info("injuries: %d stored, %d unmatched %s", n_inj, len(unmatched), unmatched[:10])

    def lines():
        log.info("game lines: %d stored", load_game_lines([today, today + timedelta(days=1)]))

    def props():
        n_props, unmatched_props, pre = load_player_props(prop_dates)
        pregame_games.update(pre)
        log.info("player props: %d stored for %d dates, %d unmatched %s", n_props, len(prop_dates), len(unmatched_props), unmatched_props[:10])

    feeds = {"injuries": (injuries, "ESPN feed failed, predicting with the most recent stored report"),
             "game lines": (lines, "ESPN scoreboard failed, keeping the stored lines"),
             "player props": (props, "failed, continuing without them")}
    todo = list(feeds)
    for attempt, wait in enumerate((0, *retry_waits)):
        if wait:
            log.info("ESPN: %s failed, trying again in %d s", ", ".join(todo), wait)
            time.sleep(wait)
        last = attempt == len(retry_waits)
        failed = []
        for name in todo:
            fn, why = feeds[name]
            try:
                fn()
            except Exception as e:
                failed.append(name)
                if last:
                    log.exception("%s: %s", name, why)
                else:
                    log.warning("%s: ESPN failed (%s)", name, e)
        if not failed:
            break
        todo = failed
    return pregame_games


def _injury_statuses(today) -> dict[int, str]:
    return {pid: inj["status"] for pid, inj in injury_report(today).items()}


def _has_predictions(today, started: set[str]) -> bool:
    with engine.connect() as conn:
        q = select(func.count()).select_from(Prediction).where(Prediction.game_date == today)
        if started:
            q = q.where(Prediction.game_id.not_in(started))
        return bool(conn.execute(q).scalar())


def early_update(today, started: set[str] = frozenset()) -> None:
    """A refresh tick with no game about to tip: show picks and injury news as early as they're posted, without the
    cost of a full refresh every 15 minutes. Pulls the injury report, game lines and DraftKings props; re-predicts only
    if the injury report changed (or today has no predictions yet), since reading the box-score history is the
    expensive part (Supabase egress); then re-freezes the picks of games not started or settled and logs the
    provisional top 5. Nothing is locked here: games settle at their last refresh before tip-off as before."""
    init_db()
    before = _injury_statuses(today)
    pregame_games = _load_espn_feeds(today, refresh_only=True)
    after = _injury_statuses(today)
    changed = {pid for pid in before.keys() | after.keys() if before.get(pid) != after.get(pid)}
    if changed or not _has_predictions(today, started):
        why = f"{len(changed)} injury statuses changed" if changed else "no predictions stored yet"
        slate = predict_slate(load_frames(), today, persist=True, started=started)
        log.info("early update: re-predicted %d players (%s)", len(slate["predictions"]), why)
    else:
        log.info("early update: injury report unchanged, keeping the stored predictions")
    try:
        frozen = pregame_games - top5.settled_games(today)
        n = snapshot_pregame(frozen, ("final",))
        log.info("early update: %d picks frozen for %d games with lines; top 5 log: %d picks on the board",
                 n, len(frozen), top5.record_seen(today))
    except Exception:
        log.exception("early update: pick snapshots / top 5 log failed")


def _ingest(today) -> bool:
    try:
        n_team, n_player = load_season_logs(CURRENT_SEASON, since=today - timedelta(days=RELOAD_DAYS))
        log.info("box scores: %d team-games, %d player-games", n_team, n_player)
        _fill_gaps_from_espn(today)
    except Exception:
        log.exception("box scores: stats.nba.com failed; falling back to ESPN box scores")
        # Same host as the box scores, so don't wait out the same timeouts for rosters and the schedule
        # (the schedule is already stored through the end of the season).
        try:
            dates = [today - timedelta(days=i) for i in range(RELOAD_DAYS, 0, -1)]
            n_team, n_player, unmatched = load_espn_logs(CURRENT_SEASON, dates)
            log.info("box scores (ESPN): %d team-games, %d player-games, %d unmatched %s", n_team, n_player, len(unmatched), unmatched[:10])
            return True
        except Exception:
            log.exception("box scores: ESPN fallback failed too; continuing with the data already stored")
            return False
    try:
        load_players(CURRENT_SEASON)
        load_schedule(CURRENT_SEASON)
    except Exception:
        log.exception("rosters/schedule: stats.nba.com failed; keeping what's stored")
    return True


def _fill_gaps_from_espn(today) -> None:
    """stats.nba.com's game log sometimes leaves out a finished game for days (MIL@MIA on 2026-11-18, DEN@NOP on
    2026-11-14), which leaves it "scheduled" and its picks pending. Load just those games from ESPN instead.
    ESPN only returns completed games, so a postponed one simply stays scheduled."""
    with engine.connect() as conn:
        missing = conn.execute(select(Game.id, Game.date).where(
            Game.season == CURRENT_SEASON, Game.status != "final",
            Game.date < today, Game.date >= today - timedelta(days=GAP_FILL_DAYS))).all()
    if not missing:
        return
    try:
        n_team, n_player, unmatched = load_espn_logs(CURRENT_SEASON, sorted({d for _, d in missing}), only={g for g, _ in missing})
        log.info("box scores (ESPN, %d games missing from stats.nba.com): %d team-games, %d player-games, %d unmatched %s",
                 len(missing), n_team, n_player, len(unmatched), unmatched[:10])
    except Exception:
        log.exception("box scores: ESPN gap fill failed; those games stay pending until a later run")


LATE_TIP_GRACE = timedelta(minutes=20)  # a game still "pre" this long after its scheduled tip counts as starting now


def _tipping_soon(tipoffs: list[dict], within: timedelta, now: datetime | None = None) -> list[dict]:
    """Games that haven't started and are scheduled to tip off within `within` (or are a little late)."""
    now = now or datetime.now(timezone.utc)
    return [g for g in tipoffs if g["state"] == "pre" and -LATE_TIP_GRACE <= g["start"] - now <= within]


def _game_ids(today, tipoffs: list[dict]) -> set[str]:
    """Our game ids for ESPN scoreboard entries (matched on today's home/away teams)."""
    from app.models import Team

    init_db()
    with engine.connect() as conn:
        abbr_to_id = dict(conn.execute(select(Team.abbr, Team.id)).all())
        by_matchup = {(h, a): gid for gid, h, a in conn.execute(
            select(Game.id, Game.home_team_id, Game.away_team_id).where(Game.date == today)).all()}
    return {by_matchup.get((abbr_to_id.get(g["home"]), abbr_to_id.get(g["away"]))) for g in tipoffs} - {None}


def _grade_finished(today, tipoffs: list[dict]) -> None:
    """Load box scores for today's games ESPN shows as over, so their picks get graded on the next refresh tick after
    the final buzzer (an afternoon tip-off is settled by evening, not at the next morning's run). Only games not stored
    as final yet are downloaded, so most ticks this is one small query. The morning run re-pulls these games from
    stats.nba.com (RELOAD_DAYS), which corrects any ESPN difference. Never stops the refresh."""
    finished = [g for g in tipoffs if g.get("completed")]
    if not finished:
        return
    try:
        ids = _game_ids(today, finished)
        with engine.connect() as conn:
            todo = set(conn.execute(select(Game.id).where(Game.id.in_(ids), Game.status != "final")).scalars())
        if not todo:
            return
        n_team, n_player, unmatched = load_espn_logs(CURRENT_SEASON, [today], only=todo)
        with engine.begin() as conn:
            n_filled = conn.execute(FILL_ACTUALS).rowcount
        log.info("finished today (ESPN, %d games): %d team-games, %d player-games, %d unmatched %s; graded %d predictions",
                 len(todo), n_team, n_player, len(unmatched), unmatched[:10], n_filled)
    except Exception:
        log.exception("grading today's finished games failed; they'll be graded at a later run")


def _started(tipoffs: list[dict]) -> list[dict]:
    return [g for g in tipoffs if g["state"] != "pre"]


def _lock_started(today, started_ids: set[str]) -> None:
    """Settle the top 5 for games that tipped off without being settled at their last refresh (that refresh failed or
    didn't run). Runs before this run re-freezes any pick, so it sees the board as it stood at their tip-off. Never
    stops the refresh."""
    if not started_ids:
        return
    try:
        n_games, n_picks = top5.settle(today, started_ids)
        if n_games:
            log.info("top 5 settled at tip-off: %d games just started, %d of their picks locked in", n_games, n_picks)
    except Exception:
        log.exception("top 5 lock: failed, continuing")


def _last_refresh(soon: list[dict], now: datetime | None = None, every: timedelta = top5.LOCK_WITHIN) -> list[dict]:
    """The games among `soon` whose next refresh (`every` from now) would come after tip-off, so this one is their last."""
    now = now or datetime.now(timezone.utc)
    return [g for g in soon if g["start"] - now <= every]


def _missing_last_night(today) -> bool:
    """True if yesterday had games that aren't loaded as final yet."""
    with engine.connect() as conn:
        n = conn.execute(select(func.count()).select_from(Game).where(Game.date == today - timedelta(days=1), Game.status != "final")).scalar()
    return bool(n)


if __name__ == "__main__":
    # stdout, so Railway doesn't tag every INFO line as an error (it treats stderr as errors).
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="injury refresh + re-predict only")
    parser.add_argument("--before-tip", type=int, metavar="MINUTES",
                        help="with --refresh: only run if a game tips off within this many minutes")
    parser.add_argument("--every", type=int, metavar="MINUTES", default=int(top5.LOCK_WITHIN.total_seconds() // 60),
                        help="how often the refresh cron runs: a refresh this close to a game's tip-off is its last "
                             "one, so it locks that game's top 5 (default %(default)s)")
    args = parser.parse_args()
    if args.before_tip is not None and not args.refresh:
        parser.error("--before-tip needs --refresh")
    started_ids: set[str] = set()
    settle_ids: set[str] = set()
    if args.refresh:
        from app.ingest import nba_client

        try:
            tipoffs = nba_client.espn_tipoffs(today_et())
        except Exception as e:
            # ESPN occasionally answers with an empty body for a minute or two. Nothing on this tick can run
            # without the schedule, and the next tick is 15 minutes away, so skip quietly instead of crashing
            # the deployment (which Railway reports as a crashed service).
            log.warning("ESPN scoreboard unavailable (%s); skipping this refresh tick", e)
            sys.exit(0)
        try:
            started_ids = _game_ids(today_et(), _started(tipoffs))
        except Exception:
            log.exception("matching started games failed; continuing")
        _lock_started(today_et(), started_ids)
        _grade_finished(today_et(), tipoffs)  # before the tip-off check below, so every tick grades
    if args.before_tip is not None:
        soon = _tipping_soon(tipoffs, timedelta(minutes=args.before_tip))
        if not soon:
            if not any(g["state"] == "pre" for g in tipoffs):
                log.info("no games left to tip off today; nothing to refresh")
                sys.exit(0)
            log.info("no game tips off in the next %d minutes; early update of injuries and lines", args.before_tip)
            early_update(today_et(), started_ids)
            sys.exit(0)
        log.info("tipping off soon: %s", ", ".join(f"{g['away']}@{g['home']} {g['start']:%H:%M}Z" for g in soon))
        try:
            settle_ids = _game_ids(today_et(), _last_refresh(soon, every=timedelta(minutes=args.every)))
        except Exception:
            log.exception("matching games to settle failed; they'll settle at tip-off")
    if not run(args.refresh, started_ids, settle_ids):
        sys.exit(1)  # so Railway still shows the run as failed
