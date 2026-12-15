# src/llm/formatting.py

import copy

DECIMALS_BY_KEY = {
    "home_implied_prob": 2,
    "away_implied_prob": 2,
    "home_decimal_odds": 2,
    "away_decimal_odds": 2,
    "win_pct": 2,
}
DEFAULT_DECIMALS = 1

LEADER_RULES = {
    "net_rating": "higher",
    "offensive_rating": "higher",
    "defensive_rating": "lower",
    "pace": None,
}

FORM_WINDOW_KEYS = ("last_10", "last_5", "last_3")

# Update the existing lookup too (fix 3):
#   "home_implied_prob": 2,
#   "away_implied_prob": 2,

def pick_leader(home_value: float, away_value: float, rule: str,
                home_team: str, away_team: str, tie_decimals: int = 1) -> str:
    if rule not in ("higher", "lower"):
        raise ValueError(f"unknown leader rule: {rule!r}")
    gap = home_value - away_value
    if round(gap, tie_decimals) == 0:
        return "even"
    if rule == "higher":
        return home_team if gap > 0 else away_team
    else:
        return home_team if gap < 0 else away_team

def add_leaders(prediction: dict) -> dict:
    new_dict = copy.deepcopy(prediction)
    home_team = prediction["home_team"]
    away_team = prediction["away_team"]

    for window in FORM_WINDOW_KEYS:
        for stat in LEADER_RULES:
            entry = new_dict["context"]["form"][window][stat]
            entry.pop("difference", None)
            rule = LEADER_RULES[stat]
            if rule is None:
                continue
            entry["leader"] = pick_leader(entry["home"], entry["away"], rule, home_team, away_team)
            entry["gap"] = abs(entry["home"] - entry["away"])

    return new_dict

def round_for_llm(obj, key=None):
    if isinstance(obj, dict):
        return {k: round_for_llm(v, k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_for_llm(v, key) for v in obj]
    if isinstance(obj, float):  # bool is not a float, so bools are untouched
        decimals = DECIMALS_BY_KEY.get(key, DEFAULT_DECIMALS)
        return round(obj, decimals) + 0.0  # + 0.0 turns -0.0 into 0.0
    return obj

def prepare_for_llm(prediction: dict) -> dict:
    return round_for_llm(add_leaders(prediction))

def check_no_difference_keys(obj) -> bool:
    """True if no "difference" key appears anywhere in the nested structure."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "difference" or not check_no_difference_keys(v):
                return False
        return True
    if isinstance(obj, list):
        return all(check_no_difference_keys(v) for v in obj)
    return True