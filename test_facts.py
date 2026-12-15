# test_facts.py  (run from the repo root: python test_facts.py)
import json
import re

import pandas as pd

from src.prediction.logistic_regression import FEATURE_PATH
from src.prediction.predict import predict_game
from src.llm.formatting import LEADER_RULES, FORM_WINDOW_KEYS
from src.llm.facts import (
    fmt, thin_window_suffix, form_sentence, market_facts, caveat_facts,
    early_season_warning, build_llm_view,
    STAT_LABELS, WINDOW_LABELS, WINDOW_SIZES, INJURY_CAVEAT, INJURY_SUMMARY,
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


def games_word(n):
    return f"{n} game" if n == 1 else f"{n} games"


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

assert early_season_warning(True).startswith("Warning:")
assert early_season_warning(False) == ""

full = {f"{side}_{w}_games_available": WINDOW_SIZES[w]
        for side in ("home", "away") for w in WINDOW_SIZES}
assert caveat_facts(full, "MIA", "DET") == [INJURY_CAVEAT]
thin = dict(full, home_last_10_games_available=4)
assert caveat_facts(thin, "MIA", "DET") == [
    "Last 10 form window is based on limited data (MIA 4 games, DET 10 games).",
    INJURY_CAVEAT,
]
c = caveat_facts({k: 1 for k in full}, "ORL", "BKN")
assert len(c) == 4 and c[-1] == INJURY_CAVEAT
assert c[0] == "Last 10 form window is based on limited data (ORL 1 game, BKN 1 game)."
print("unit checks passed")

df = pd.read_parquet(FEATURE_PATH)

# --- 2. MIA vs DET: the game the model got wrong ---
pred = predict_game("0021600509", df)
before = json.dumps(pred, sort_keys=True)
view = build_llm_view(pred)
assert json.dumps(pred, sort_keys=True) == before, "build_llm_view modified the prediction"

assert list(view) == ["game", "required context", "facts", "required caveats", "summary facts"]
assert view["game"]["game line"] == "MIA (home) vs DET (away), 2017-01-01, 2016-17 season."
form = view["facts"]["form"]
assert len(form) == 12
assert "Last 3 net rating: MIA -9.8, DET -4.1. DET leads by 5.6." in form
assert "Last 10 defensive rating (lower is better): MIA 105.1, DET 112.2. MIA leads by 7.1." in form
assert view["required context"] == [
    "Net rating leader differs by window: last 10 MIA, last 5 MIA, last 3 DET.",
    "Offensive rating leader differs by window: last 10 MIA, last 5 MIA, last 3 DET.",
    "Defensive rating leader differs by window: last 10 MIA, last 5 MIA, last 3 DET.",
]
assert any("DET 70% (market favorite), MIA 30% (market underdog)" in f for f in view["facts"]["market"])
assert any("MIA 3.24" in f and "DET 1.36" in f for f in view["facts"]["market"])
assert view["facts"]["splits"] == [
    "Splits this season (up to last 10 home or road games): "
    "MIA at home net rating -1.1, win percentage 30%; "
    "DET on the road net rating 2.7, win percentage 50%."
]
assert view["required caveats"] == [INJURY_CAVEAT]
assert view["summary facts"] == ["DET is the market favorite at 70% implied probability.", INJURY_SUMMARY]
assert "required warning" not in view
print("MIA vs DET facts correct")

# --- 3. LAL vs GSW ---
view = build_llm_view(predict_game("0022200964", df))
assert view["required context"] == [
    "Defensive rating leader differs by window: last 10 LAL, last 5 GSW, last 3 GSW."
]
assert len(view["facts"]["form"]) == 12
assert view["required caveats"] == [INJURY_CAVEAT]
assert "required warning" not in view
print("LAL vs GSW facts correct")

# --- 4. ORL vs BKN: early season ---
view = build_llm_view(predict_game("0022400077", df))
assert list(view) == ["game", "required warning", "facts", "required caveats", "summary facts"]
assert view["required warning"] == early_season_warning(True)
assert "required context" not in view            # all windows hold the same single game
form12 = view["facts"]["form"]
assert len(form12) == 12
assert all(f.endswith("(limited data: ORL 1 game, BKN 1 game)") for f in form12)
assert len(view["facts"]["splits"]) == 1 and "not meaningful" in view["facts"]["splits"][0]
assert view["required caveats"] == [
    "Last 10 form window is based on limited data (ORL 1 game, BKN 1 game).",
    "Last 5 form window is based on limited data (ORL 1 game, BKN 1 game).",
    "Last 3 form window is based on limited data (ORL 1 game, BKN 1 game).",
    INJURY_CAVEAT,
]
print("ORL vs BKN facts correct")

# --- 5. Structure and leak checks on the whole view ---
assert set(view["facts"]) == {"market", "form", "splits", "schedule"}
assert "data quality" not in view
dumped = json.dumps(view)
assert "-0.0" not in dumped
assert "difference" not in dumped.lower()
assert "splits_note" not in dumped and "game_id" not in dumped
assert not any("_" in t for t in all_strings(view)), "an underscore (field name) leaked"
print("structure checks passed")

# --- 6. Sweep: every game, facts recomputed independently ---
n_games = 0
n_disagree = 0
n_warning = 0
for gid in df["GAME_ID"]:
    p = predict_game(gid, df)
    v = build_llm_view(p)
    json.dumps(v)
    assert not any("_" in t for t in all_strings(v)), f"{gid}: underscore leaked"
    assert "data quality" not in v, f"{gid}: data quality key present"

    home, away = p["home_team"], p["away_team"]
    dq = p["data_quality"]
    raw_form = p["context"]["form"]
    sentences = v["facts"]["form"]
    assert len(sentences) == 12, f"{gid}: form should have 12 sentences"

    # 6a. form sentences: values, leader, thin-window note
    idx = 0
    expected_leaders = {stat: [] for stat in LEADER_RULES}
    thin_windows = []
    for window in FORM_WINDOW_KEYS:
        n = WINDOW_SIZES[window]
        limited = dq[f"home_{window}_games_available"] < n or dq[f"away_{window}_games_available"] < n
        if limited:
            thin_windows.append(window)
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

    # 6b. required context: present exactly when leaders differ across windows
    expected_stats = [s for s, ls in expected_leaders.items()
                      if len({l for l in ls if l != "even"}) > 1]
    notes = v.get("required context", [])
    assert ("required context" in v) == bool(expected_stats), f"{gid}: required context presence wrong"
    assert len(notes) == len(expected_stats), f"{gid}: disagreement count wrong"
    for note, stat in zip(notes, expected_stats):
        assert note.startswith(STAT_LABELS[stat].capitalize() + " leader differs"), f"{gid}: {note!r}"
    n_disagree += len(notes)

    # 6c. market: percentages sum to 100, favorite wording matches
    pcts = [int(x) for x in re.findall(r"(\d+)%", v["facts"]["market"][0])]
    assert sum(pcts) == 100, f"{gid}: percentages {pcts}"
    assert len(v["facts"]["market"]) == 2

    # 6d. splits: one fact with both teams, or the early-season notice
    splits = v["facts"]["splits"]
    assert len(splits) == 1, f"{gid}: splits should be a single fact"
    if dq["early_season"]:
        assert "not meaningful" in splits[0], f"{gid}: splits leaked early"
    else:
        s = p["context"]["splits"]
        hs, as_ = s["home_team_at_home"], s["away_team_on_road"]
        assert (f"{home} at home net rating {fmt(hs['net_rating'])}, "
                f"win percentage {int(round(hs['win_pct'] * 100))}%") in splits[0], f"{gid}: {splits[0]!r}"
        assert (f"{away} on the road net rating {fmt(as_['net_rating'])}, "
                f"win percentage {int(round(as_['win_pct'] * 100))}%") in splits[0], f"{gid}: {splits[0]!r}"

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

    # 6f. required warning: present exactly when either team has < 10 prior games
    thin10 = dq["home_last_10_games_available"] < 10 or dq["away_last_10_games_available"] < 10
    assert ("required warning" in v) == thin10, f"{gid}: warning presence wrong"
    assert bool(dq["early_season"]) == thin10, f"{gid}: early_season flag disagrees with counts"
    n_warning += thin10

    # 6g. required caveats: one per thin window, injury sentence always last
    caveats = v["required caveats"]
    assert len(caveats) == len(thin_windows) + 1, f"{gid}: caveat count wrong"
    assert caveats[-1] == INJURY_CAVEAT, f"{gid}: injury caveat not last"
    for caveat, window in zip(caveats, thin_windows):
        n = WINDOW_SIZES[window]
        h_n = dq[f"home_{window}_games_available"]
        a_n = dq[f"away_{window}_games_available"]
        want = (f"{WINDOW_LABELS[window]} form window is based on limited data "
                f"({home} {games_word(h_n)}, {away} {games_word(a_n)}).")
        assert caveat == want, f"{gid}: {caveat!r} vs {want!r}"

    # 6h. summary facts: favorite and percentage match the rounded market numbers
    home_pct = int(round(p["market"]["home_implied_prob"] * 100))
    if home_pct > 50:
        want = f"{home} is the market favorite at {home_pct}% implied probability."
    elif home_pct < 50:
        want = f"{away} is the market favorite at {100 - home_pct}% implied probability."
    else:
        want = f"There is no market favorite: {home} 50%, {away} 50% implied probability."
    assert v["summary facts"] == [want, INJURY_SUMMARY], f"{gid}: {v['summary facts']!r}"

    # 6i. key order is reading order
    keys = list(v)
    assert keys[0] == "game" and keys[-2:] == ["required caveats", "summary facts"], f"{gid}: {keys}"
    n_games += 1

print(f"sweep passed for {n_games} games "
      f"({n_disagree} disagreement notes, {n_warning} early-season warnings)")
print("\nALL CHECKS PASSED")