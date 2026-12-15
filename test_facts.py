# test_facts.py  (run from the repo root: python test_facts.py)
import json
import re

import pandas as pd

from src.prediction.logistic_regression import FEATURE_PATH
from src.prediction.predict import predict_game
from src.llm.formatting import LEADER_RULES, FORM_WINDOW_KEYS
from src.llm.facts import (
    fmt, thin_window_suffix, form_sentence, market_facts,
    build_llm_view, STAT_LABELS, WINDOW_LABELS, WINDOW_SIZES,
)


def all_strings(obj):
    """Every key and every string value in a nested structure."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from all_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from all_strings(v)
    elif isinstance(obj, str):
        yield obj


def expected_leader(h, a, rule, home, away):
    """Independent leader logic, written separately from pick_leader."""
    gap = h - a
    if round(abs(gap), 1) == 0:
        return "even"
    if rule == "higher":
        return home if gap > 0 else away
    return home if gap < 0 else away


def stat_label(stat):
    label = STAT_LABELS[stat]
    return label + " (lower is better)" if LEADER_RULES[stat] == "lower" else label


# --- 1. Unit checks on small helpers ---
assert fmt(-0.03) == "0.0"           # no negative zero
assert fmt(104.249) == "104.2"
assert fmt(-0.9) == "-0.9"

dq = {"home_last_10_games_available": 1, "away_last_10_games_available": 1}
assert thin_window_suffix("last_10", dq, "ORL", "BKN") == " (limited data: ORL 1 game, BKN 1 game)"
dq = {"home_last_10_games_available": 2, "away_last_10_games_available": 10}
assert thin_window_suffix("last_10", dq, "ORL", "BKN") == " (limited data: ORL 2 games, BKN 10 games)"
dq = {"home_last_10_games_available": 10, "away_last_10_games_available": 10}
assert thin_window_suffix("last_10", dq, "ORL", "BKN") == ""

s = form_sentence("last_10", "defensive_rating",
                  {"home": 105.1, "away": 112.2, "leader": "MIA", "gap": 7.1}, "MIA", "DET", "")
assert s == "Last 10 defensive rating (lower is better): MIA 105.1, DET 112.2. MIA leads by 7.1.", s
s = form_sentence("last_10", "pace", {"home": 96.4, "away": 94.3}, "MIA", "DET", "")
assert s == "Last 10 pace: MIA 96.4, DET 94.3.", s
s = form_sentence("last_5", "net_rating",
                  {"home": 1.0, "away": 1.0, "leader": "even", "gap": 0.0}, "MIA", "DET", "")
assert s.endswith(" Even."), s

tie = {"home_team": "AAA", "away_team": "BBB",
       "market": {"home_implied_prob": 0.5, "home_decimal_odds": 1.9, "away_decimal_odds": 1.9}}
assert "(no market favorite)" in market_facts(tie)[0]
print("unit checks passed")

df = pd.read_parquet(FEATURE_PATH)

# --- 2. MIA vs DET: the game the model got wrong ---
pred = predict_game("0021600509", df)
before = json.dumps(pred, sort_keys=True)
view = build_llm_view(pred)
assert json.dumps(pred, sort_keys=True) == before, "build_llm_view modified the prediction"

form = view["facts"]["form"]
assert "Last 3 net rating: MIA -9.8, DET -4.1. DET leads by 5.6." in form
assert "Last 10 defensive rating (lower is better): MIA 105.1, DET 112.2. MIA leads by 7.1." in form
assert "Net rating leader differs by window: last 10 MIA, last 5 MIA, last 3 DET." in form
assert any("DET 70% (market favorite), MIA 30% (market underdog)" in f for f in view["facts"]["market"])
assert any("MIA 3.24" in f and "DET 1.36" in f for f in view["facts"]["market"])
expected = (dq["home_last_10_games_available"] < 10
            or dq["away_last_10_games_available"] < 10)
assert ("required warning" in view) == expected
print("MIA vs DET facts correct")

# --- 3. LAL vs GSW ---
view = build_llm_view(predict_game("0022200964", df))
form = view["facts"]["form"]
assert "Defensive rating leader differs by window: last 10 LAL, last 5 GSW, last 3 GSW." in form
assert not any(f.startswith("Net rating leader differs") for f in form)
print("LAL vs GSW facts correct")

# --- 4. ORL vs BKN: early season ---
view = build_llm_view(predict_game("0022400077", df))
form12 = view["facts"]["form"][:12]
assert all(f.endswith("(limited data: ORL 1 game, BKN 1 game)") for f in form12)
assert len(view["facts"]["splits"]) == 1 and "not meaningful" in view["facts"]["splits"][0]
assert view["data quality"]["early season"] is True
print("ORL vs BKN facts correct")

# --- 5. Structure and leak checks on the whole view ---
assert set(view) == {"game", "facts", "data quality"}
assert set(view["facts"]) == {"market", "form", "splits", "schedule"}
dumped = json.dumps(view)
assert "-0.0" not in dumped
assert "difference" not in dumped.lower()
assert "splits_note" not in dumped and "game_id" not in dumped
assert not any("_" in t for t in all_strings(view)), "an underscore (field name) leaked"
print("structure checks passed")

# --- 6. Sweep: every game, facts recomputed independently ---
n_games = 0
n_disagree = 0
for gid in df["GAME_ID"]:
    p = predict_game(gid, df)
    v = build_llm_view(p)
    json.dumps(v)
    assert not any("_" in t for t in all_strings(v)), f"{gid}: underscore leaked"

    home, away = p["home_team"], p["away_team"]
    dq = p["data_quality"]
    raw_form = p["context"]["form"]
    sentences = v["facts"]["form"]

    # 6a. form sentences: values, leader, thin-window note
    idx = 0
    expected_leaders = {stat: [] for stat in LEADER_RULES}
    for window in FORM_WINDOW_KEYS:
        n = WINDOW_SIZES[window]
        limited = dq[f"home_{window}_games_available"] < n or dq[f"away_{window}_games_available"] < n
        for stat, rule in LEADER_RULES.items():
            h, a = raw_form[window][stat]["home"], raw_form[window][stat]["away"]
            sent = sentences[idx]
            idx += 1
            prefix = f"{WINDOW_LABELS[window]} {stat_label(stat)}: {home} {fmt(h)}, {away} {fmt(a)}."
            assert sent.startswith(prefix), f"{gid}: {sent!r} vs {prefix!r}"
            assert ("(limited data" in sent) == limited, f"{gid}: thin-window flag wrong"
            if rule is None:
                assert "leads" not in sent and "Even" not in sent, f"{gid}: pace got a leader"
            else:
                leader = expected_leader(h, a, rule, home, away)
                expected_leaders[stat].append(leader)
                if leader == "even":
                    assert " Even." in sent and "leads" not in sent, f"{gid}: {sent!r}"
                else:
                    assert f"{leader} leads by {fmt(abs(h - a))}." in sent, f"{gid}: {sent!r}"

    # 6b. disagreement notes: count and stat
    expected_stats = [s for s, ls in expected_leaders.items()
                      if len({l for l in ls if l != 'even'}) > 1]
    notes = sentences[12:]
    assert len(notes) == len(expected_stats), f"{gid}: disagreement count wrong"
    for note, stat in zip(notes, expected_stats):
        assert note.startswith(STAT_LABELS[stat].capitalize() + " leader differs"), f"{gid}: {note!r}"
    n_disagree += len(notes)

    # 6c. market: percentages sum to 100, favorite wording matches
    pcts = [int(x) for x in re.findall(r"(\d+)%", v["facts"]["market"][0])]
    assert sum(pcts) == 100, f"{gid}: percentages {pcts}"
    assert len(v["facts"]["market"]) == 2

    # 6d. splits: conditional on early season
    splits = v["facts"]["splits"]
    if dq["early_season"]:
        assert len(splits) == 1 and "not meaningful" in splits[0], f"{gid}: splits leaked early"
    else:
        s = p["context"]["splits"]
        assert len(splits) == 2, f"{gid}: expected two split facts"
        assert f"net rating {fmt(s['home_team_at_home']['net_rating'])}" in splits[0]
        assert f"win percentage {int(round(s['home_team_at_home']['win_pct'] * 100))}%" in splits[0]
        assert f"net rating {fmt(s['away_team_on_road']['net_rating'])}" in splits[1]

    # 6e. schedule: counts and back-to-back wording
    sched = p["context"]["schedule"]
    sf = v["facts"]["schedule"]
    assert len(sf) == 4
    assert f"{home} {sched['rest_days']['home']}, {away} {sched['rest_days']['away']}" in sf[0]
    flags = (sched["is_back_to_back"]["home"], sched["is_back_to_back"]["away"])
    if flags == (False, False):
        assert sf[1] == "Neither team is on a back-to-back.", f"{gid}: {sf[1]!r}"
    elif flags == (True, True):
        assert sf[1] == "Both teams are on a back-to-back.", f"{gid}: {sf[1]!r}"
    else:
        assert sf[1] == f"{home if flags[0] else away} is on a back-to-back.", f"{gid}: {sf[1]!r}"

    # 6f. data quality block
    assert v["data quality"]["early season"] == bool(dq["early_season"])
    n_games += 1

print(f"sweep passed for {n_games} games ({n_disagree} disagreement notes in total)")
print("\nALL CHECKS PASSED")