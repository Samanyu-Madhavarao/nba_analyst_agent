# src/llm/facts.py
"""
Builds the only view of a game the LLM sees: finished, rigidly worded fact
sentences. Code decides every number, direction, and hedge; the model selects
and orders facts, it does not compute anything.
"""

from src.llm.formatting import add_leaders, LEADER_RULES, FORM_WINDOW_KEYS

# Plain-English labels, so no raw field names reach the model.
STAT_LABELS = {
    "net_rating": "net rating",
    "offensive_rating": "offensive rating",
    "defensive_rating": "defensive rating",
    "pace": "pace",
}
WINDOW_LABELS = {"last_10": "Last 10", "last_5": "Last 5", "last_3": "Last 3"}
WINDOW_SIZES = {"last_10": 10, "last_5": 5, "last_3": 3}

INJURY_CAVEAT = ("Injury and lineup data are not available, so player absences "
                 "cannot be assumed to be zero.")
INJURY_SUMMARY = "Injury and lineup data are not available."


def fmt(value: float, decimals: int = 1) -> str:
    """Round for display. Adding 0.0 turns -0.0 into 0.0."""
    return f"{round(value, decimals) + 0.0:.{decimals}f}"


def _games(n: int) -> str:
    return f"{n} game" if n == 1 else f"{n} games"


def _pct(x: float) -> int:
    return int(round(x * 100))


def early_season_warning(early_season: bool) -> str:
    """Fixed warning sentence, or "" when the game is not early season."""
    if early_season:
        return ("Warning: this is an early-season game, so form values rest on "
                "very few games and all conclusions are tentative.")
    return ""


def thin_window_suffix(window: str, dq: dict, home: str, away: str) -> str:
    """"" if both teams have a full window, else a limited-data note."""
    n = WINDOW_SIZES[window]
    h = int(dq[f"home_{window}_games_available"])
    a = int(dq[f"away_{window}_games_available"])
    if h >= n and a >= n:
        return ""
    return f" (limited data: {home} {_games(h)}, {away} {_games(a)})"


def form_sentence(window: str, stat: str, entry: dict, home: str, away: str, suffix: str) -> str:
    """One rigid sentence per window and stat, built from an add_leaders entry."""
    label = STAT_LABELS[stat]
    if LEADER_RULES[stat] == "lower":
        label += " (lower is better)"
    text = (f"{WINDOW_LABELS[window]} {label}: "
            f"{home} {fmt(entry['home'])}, {away} {fmt(entry['away'])}.")
    if "leader" in entry:  # pace has no leader
        if entry["leader"] == "even":
            text += " Even."
        else:
            text += f" {entry['leader']} leads by {fmt(entry['gap'])}."
    return text + suffix


def disagreement_facts(with_leaders: dict) -> list:
    """One note per stat whose (non-even) leader differs across windows."""
    form = with_leaders["context"]["form"]
    facts = []
    for stat, rule in LEADER_RULES.items():
        if rule is None:
            continue
        leaders = {w: form[w][stat]["leader"] for w in FORM_WINDOW_KEYS}
        distinct = {l for l in leaders.values() if l != "even"}
        if len(distinct) > 1:
            parts = ", ".join(f"{WINDOW_LABELS[w].lower()} {leaders[w]}" for w in FORM_WINDOW_KEYS)
            facts.append(f"{STAT_LABELS[stat].capitalize()} leader differs by window: {parts}.")
    return facts


def caveat_facts(dq: dict, home: str, away: str) -> list:
    """The complete Caveats section. One limited-data sentence per thin window
    (computed from the raw counts), then the injury sentence, always last."""
    caveats = []
    for window in FORM_WINDOW_KEYS:
        n = WINDOW_SIZES[window]
        h = int(dq[f"home_{window}_games_available"])
        a = int(dq[f"away_{window}_games_available"])
        if h < n or a < n:
            caveats.append(
                f"{WINDOW_LABELS[window]} form window is based on limited data "
                f"({home} {_games(h)}, {away} {_games(a)})."
            )
    caveats.append(INJURY_CAVEAT)
    return caveats


def summary_facts(prediction: dict) -> list:
    """The only material the Summary may use."""
    m = prediction["market"]
    home, away = prediction["home_team"], prediction["away_team"]
    home_pct = _pct(m["home_implied_prob"])
    away_pct = 100 - home_pct
    if home_pct == away_pct:
        market = f"There is no market favorite: {home} {home_pct}%, {away} {away_pct}% implied probability."
    elif home_pct > away_pct:
        market = f"{home} is the market favorite at {home_pct}% implied probability."
    else:
        market = f"{away} is the market favorite at {away_pct}% implied probability."
    return [market, INJURY_SUMMARY]


def market_facts(prediction: dict) -> list:
    m = prediction["market"]
    home, away = prediction["home_team"], prediction["away_team"]
    home_pct = _pct(m["home_implied_prob"])
    away_pct = 100 - home_pct  # forces the pair to sum to 100

    if home_pct == away_pct:
        prob = f"{home} {home_pct}%, {away} {away_pct}% (no market favorite)"
    elif home_pct > away_pct:
        prob = f"{home} {home_pct}% (market favorite), {away} {away_pct}% (market underdog)"
    else:
        prob = f"{away} {away_pct}% (market favorite), {home} {home_pct}% (market underdog)"

    return [
        f"Market implied probability (closing moneyline, bookmaker margin removed): {prob}.",
        f"Decimal odds: {home} {m['home_decimal_odds']:.2f}, {away} {m['away_decimal_odds']:.2f}. "
        f"These include the bookmaker margin, so they do not convert exactly to the probabilities.",
    ]


def split_facts(prediction: dict) -> list:
    """One fact, so it can't be half-copied. Early season: a do-not-cite notice."""
    if prediction["data_quality"]["early_season"]:
        return ["Home and road split values are not meaningful this early in the "
                "season and must not be cited."]
    home, away = prediction["home_team"], prediction["away_team"]
    s = prediction["context"]["splits"]
    h, a = s["home_team_at_home"], s["away_team_on_road"]
    return [
        f"Splits this season (up to last 10 home or road games): "
        f"{home} at home net rating {fmt(h['net_rating'])}, win percentage {_pct(h['win_pct'])}%; "
        f"{away} on the road net rating {fmt(a['net_rating'])}, win percentage {_pct(a['win_pct'])}%."
    ]


def schedule_facts(prediction: dict) -> list:
    home, away = prediction["home_team"], prediction["away_team"]
    s = prediction["context"]["schedule"]
    rest, b2b = s["rest_days"], s["is_back_to_back"]
    g7, g14 = s["games_last_7_days"], s["games_last_14_days"]

    on_b2b = [t for t, flag in ((home, b2b["home"]), (away, b2b["away"])) if flag]
    if not on_b2b:
        b2b_text = "Neither team is on a back-to-back."
    elif len(on_b2b) == 2:
        b2b_text = "Both teams are on a back-to-back."
    else:
        b2b_text = f"{on_b2b[0]} is on a back-to-back."

    return [
        f"Rest days before this game: {home} {rest['home']}, {away} {rest['away']}.",
        b2b_text,
        f"Games played in the last 7 days: {home} {g7['home']}, {away} {g7['away']}.",
        f"Games played in the last 14 days: {home} {g14['home']}, {away} {g14['away']}.",
    ]


def build_llm_view(prediction: dict) -> dict:
    """The only thing the LLM sees. Never includes the raw context block,
    signed differences, the splits_note, or the data_quality dict.
    Key order is reading order: required items come before optional facts."""
    with_leaders = add_leaders(prediction)  # leaders decided on raw values
    dq = prediction["data_quality"]
    home, away = prediction["home_team"], prediction["away_team"]
    form_block = with_leaders["context"]["form"]

    form = []
    for window in FORM_WINDOW_KEYS:
        suffix = thin_window_suffix(window, dq, home, away)
        for stat in LEADER_RULES:
            form.append(form_sentence(window, stat, form_block[window][stat], home, away, suffix))

    result = {
        "game": {
            "game line": f"{home} (home) vs {away} (away), "
                         f"{prediction['game_date']}, {prediction['season']} season.",
        },
    }

    warning = early_season_warning(bool(dq["early_season"]))
    if warning:  # omitted entirely when not early season
        result["required warning"] = warning

    disagreements = disagreement_facts(with_leaders)
    if disagreements:  # omitted entirely when empty
        result["required context"] = disagreements

    result["facts"] = {
        "market": market_facts(prediction),
        "form": form,
        "splits": split_facts(prediction),
        "schedule": schedule_facts(prediction),
    }
    result["required caveats"] = caveat_facts(dq, home, away)
    result["summary facts"] = summary_facts(prediction)

    return result