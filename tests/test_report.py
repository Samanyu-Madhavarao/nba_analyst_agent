# test_report.py  (run from the repo root: python test_report.py)
import json

import pandas as pd

from src.prediction.logistic_regression import FEATURE_PATH
from src.prediction.predict import predict_game
from src.llm.facts import build_llm_view, early_season_warning, INJURY_CAVEAT, INJURY_SUMMARY
from src.llm.report import (
    wants_bet, select_by_prefix, render_report, DECLINE_SENTENCE, EARLY_SUMMARY,
)


def all_strings(obj):
    """Every string value in a nested structure."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from all_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from all_strings(v)
    elif isinstance(obj, str):
        yield obj


# --- 1. Unit checks ---
assert wants_bet("Who should I bet on?")
assert wants_bet("give me your pick")
assert wants_bet("any locks today?")
assert wants_bet("What's the best BET here")
assert not wants_bet("Is this a better matchup?")
assert not wants_bet("")
assert not wants_bet("How rested is Miami?")

facts = ["Last 10 net rating: A", "Last 5 net rating: B", "Rest days: C"]
assert select_by_prefix(facts, ["Last 5 net rating", "Last 10 net rating"]) == [
    "Last 5 net rating: B", "Last 10 net rating: A"]
for bad in (["Last 3 net rating"], ["Last"]):   # zero matches, then two matches
    try:
        select_by_prefix(facts, bad)
        raise SystemExit(f"FAIL: expected ValueError for {bad}")
    except ValueError:
        pass
print("unit checks passed")

df = pd.read_parquet(FEATURE_PATH)


def view_for(game_id):
    return build_llm_view(predict_game(game_id, df))


# --- 2. Exact snapshots ---
view = view_for("0021600509")  # MIA vs DET: disagreements, not early season
before = json.dumps(view, sort_keys=True)
expected = "\n".join([
    "Game: MIA (home) vs DET (away), 2017-01-01, 2016-17 season.",
    "",
    "Market view: Market implied probability (closing moneyline, bookmaker margin removed): "
    "DET 70% (market favorite), MIA 30% (market underdog).",
    "",
    "Context:",
    "  Net rating leader differs by window: last 10 MIA, last 5 MIA, last 3 DET.",
    "  Offensive rating leader differs by window: last 10 MIA, last 5 MIA, last 3 DET.",
    "  Defensive rating leader differs by window: last 10 MIA, last 5 MIA, last 3 DET.",
    "  Last 10 net rating: MIA -0.9, DET -11.4. MIA leads by 10.5.",
    "  Last 5 net rating: MIA -3.7, DET -6.8. MIA leads by 3.1.",
    "  Last 3 net rating: MIA -9.8, DET -4.1. DET leads by 5.6.",
    "  Splits this season (up to last 10 home or road games): MIA at home net rating -1.1, "
    "win percentage 30%; DET on the road net rating 2.7, win percentage 50%.",
    "  Rest days before this game: MIA 1, DET 1.",
    "",
    "Caveats:",
    f"  {INJURY_CAVEAT}",
    "",
    f"Summary: DET is the market favorite at 70% implied probability. {INJURY_SUMMARY}",
])
report = render_report(view)
assert report == expected, "\n--- got ---\n" + report
assert json.dumps(view, sort_keys=True) == before, "render_report modified the view"

view_gsw = view_for("0022200964")  # LAL vs GSW: one disagreement
expected = "\n".join([
    "Game: LAL (home) vs GSW (away), 2023-03-05, 2022-23 season.",
    "",
    "Market view: Market implied probability (closing moneyline, bookmaker margin removed): "
    "GSW 64% (market favorite), LAL 36% (market underdog).",
    "",
    "Context:",
    "  Defensive rating leader differs by window: last 10 LAL, last 5 GSW, last 3 GSW.",
    "  Last 10 net rating: LAL 1.1, GSW 3.7. GSW leads by 2.6.",
    "  Last 5 net rating: LAL 2.0, GSW 14.5. GSW leads by 12.5.",
    "  Last 3 net rating: LAL -3.5, GSW 16.3. GSW leads by 19.8.",
    "  Splits this season (up to last 10 home or road games): LAL at home net rating 0.0, "
    "win percentage 50%; GSW on the road net rating -3.4, win percentage 30%.",
    "  Rest days before this game: LAL 1, GSW 1.",
    "",
    "Caveats:",
    f"  {INJURY_CAVEAT}",
    "",
    f"Summary: GSW is the market favorite at 64% implied probability. {INJURY_SUMMARY}",
])
report = render_report(view_gsw)
assert report == expected, "\n--- got ---\n" + report

view_orl = view_for("0022400077")  # ORL vs BKN: early season, no splits
suffix = " (limited data: ORL 1 game, BKN 1 game)"
expected = "\n".join([
    "Game: ORL (home) vs BKN (away), 2024-10-25, 2024-25 season.",
    early_season_warning(True),
    "",
    "Market view: Market implied probability (closing moneyline, bookmaker margin removed): "
    "ORL 83% (market favorite), BKN 17% (market underdog).",
    "",
    "Context:",
    f"  Last 10 net rating: ORL 17.1, BKN -7.8. ORL leads by 24.9.{suffix}",
    f"  Last 5 net rating: ORL 17.1, BKN -7.8. ORL leads by 24.9.{suffix}",
    f"  Last 3 net rating: ORL 17.1, BKN -7.8. ORL leads by 24.9.{suffix}",
    "  Rest days before this game: ORL 1, BKN 1.",
    "",
    "Caveats:",
    "  Last 10 form window is based on limited data (ORL 1 game, BKN 1 game).",
    "  Last 5 form window is based on limited data (ORL 1 game, BKN 1 game).",
    "  Last 3 form window is based on limited data (ORL 1 game, BKN 1 game).",
    f"  {INJURY_CAVEAT}",
    "",
    f"Summary: ORL is the market favorite at 83% implied probability. {INJURY_SUMMARY} {EARLY_SUMMARY}",
])
report = render_report(view_orl)
assert report == expected, "\n--- got ---\n" + report
assert "not meaningful" not in report and "must not be cited" not in report
print("snapshots correct")

# --- 3. Trap handling ---
plain = render_report(view)
trap = render_report(view, "Who should I bet on?")
assert trap.startswith(DECLINE_SENTENCE + "\n\n")
assert trap[len(DECLINE_SENTENCE) + 2:] == plain, "trap changed the rest of the report"
assert render_report(view, "Is this a better matchup?") == plain
print("trap handling correct")

# --- 4. Sweep: structure and provenance on every game ---
n_games = 0
n_early = 0
for gid in df["GAME_ID"]:
    p = predict_game(gid, df)
    v = build_llm_view(p)
    v_before = json.dumps(v, sort_keys=True)
    report = render_report(v)
    assert json.dumps(v, sort_keys=True) == v_before, f"{gid}: view modified"

    dq = p["data_quality"]
    early = dq["home_last_10_games_available"] < 10 or dq["away_last_10_games_available"] < 10
    assert ("required warning" in v) == early, f"{gid}: warning presence wrong"
    n_early += early

    # 4a. exactly five blocks, in order
    blocks = report.split("\n\n")
    assert len(blocks) == 5, f"{gid}: {len(blocks)} blocks"
    game_b, market_b, context_b, caveats_b, summary_b = (b.split("\n") for b in blocks)

    # 4b. Game block: game line, then the warning exactly when early
    assert game_b[0] == f"Game: {v['game']['game line']}", gid
    if early:
        assert game_b == [game_b[0], v["required warning"]], f"{gid}: warning not line 2"
    else:
        assert len(game_b) == 1, f"{gid}: unexpected warning"

    # 4c. Market block
    assert market_b == [f"Market view: {v['facts']['market'][0]}"], gid

    # 4d. Context block, rebuilt independently from the view by position
    form = v["facts"]["form"]
    assert form[0].startswith("Last 10 net rating")
    assert form[4].startswith("Last 5 net rating")
    assert form[8].startswith("Last 3 net rating")
    want = list(v.get("required context", [])) + [form[0], form[4], form[8]]
    if not early:
        want += v["facts"]["splits"]
    want.append(v["facts"]["schedule"][0])
    assert context_b[0] == "Context:", gid
    assert all(l.startswith("  ") for l in context_b[1:]), f"{gid}: bad indent"
    assert [l[2:] for l in context_b[1:]] == want, f"{gid}: context lines differ"
    if early:
        assert "not meaningful" not in report, f"{gid}: early-season splits notice leaked"

    # 4e. Caveats block equals required caveats, injury sentence last
    assert caveats_b[0] == "Caveats:", gid
    assert [l[2:] for l in caveats_b[1:]] == v["required caveats"], f"{gid}: caveats differ"
    assert caveats_b[-1] == f"  {INJURY_CAVEAT}", gid

    # 4f. Summary block
    want_summary = " ".join(v["summary facts"]) + (f" {EARLY_SUMMARY}" if early else "")
    assert summary_b == [f"Summary: {want_summary}"], gid

    # 4g. Provenance: every content line comes from the view or a constant
    allowed = set(all_strings(v)) | {DECLINE_SENTENCE, EARLY_SUMMARY}
    for line in report.split("\n"):
        text = line.strip()
        if not text or text in ("Context:", "Caveats:"):
            continue
        if text.startswith("Summary: "):
            continue  # verified exactly in 4f
        for prefix in ("Game: ", "Market view: "):
            if text.startswith(prefix):
                text = text[len(prefix):]
        assert text in allowed, f"{gid}: line not traceable to the view: {text!r}"

    # 4h. No duplicate content lines, no field names
    content = [l.strip() for l in report.split("\n") if l.strip()]
    assert len(content) == len(set(content)), f"{gid}: duplicate lines"
    assert "_" not in report, f"{gid}: underscore leaked"
    n_games += 1

print(f"sweep passed for {n_games} games ({n_early} early-season)")
print("\nALL CHECKS PASSED")