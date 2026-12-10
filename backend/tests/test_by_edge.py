import pandas as pd
import pytest

from app.main import _by_edge


def _pick(stat, edge, result, units):
    return {"stat": stat, "edge": edge, "result": result, "units": units, "ev": 0.0, "prob": 0.55,
            "odds_assumed": False, "clv": None}


def test_by_edge_buckets_each_stat_and_all():
    decided = pd.DataFrame([
        _pick("pts", 0.3, "win", 0.91), _pick("pts", -0.5, "loss", -1.0),  # |edge| 0.5 is in "0.5 to 1"
        _pick("reb", 1.0, "win", 0.91), _pick("ast", -2.4, "push", 0.0), _pick("pts", 3.6, "win", 0.91),
    ])
    rows = {r["label"]: r["stats"] for r in _by_edge(decided)}
    assert list(rows) == ["Under 0.5", "0.5 to 1", "1 to 2", "2 to 3", "3 or more"]
    assert rows["Under 0.5"]["pts"]["wins"] == 1 and rows["Under 0.5"]["reb"]["picks"] == 0
    assert rows["0.5 to 1"]["all"]["losses"] == 1
    assert rows["1 to 2"]["reb"]["win_pct"] == pytest.approx(1.0)
    assert rows["2 to 3"]["ast"]["pushes"] == 1 and rows["2 to 3"]["ast"]["win_pct"] is None
    assert rows["3 or more"]["all"]["picks"] == 1
    assert sum(r["all"]["picks"] for r in rows.values()) == len(decided)
