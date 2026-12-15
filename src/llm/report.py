# src/llm/report.py
"""
Renders the fixed analyst report from the facts view. Pure formatting: every
content line is copied from the view or is a constant here. No LLM involved.
"""

import re

# Exact opening line for betting requests.
DECLINE_SENTENCE = "I only describe the data and the market's view, not betting picks."

# Added to the Summary when the early-season warning exists.
EARLY_SUMMARY = "This is an early-season game, so form values rest on very few games."

INDENT = "  "

# Which form facts the Context shows, chosen once, here. Matched by sentence
# prefix, not list index, so reordering the view can't silently change the report.
CONTEXT_FORM_PREFIXES = [
    "Last 10 net rating",
    "Last 5 net rating",
    "Last 3 net rating",
]
CONTEXT_SCHEDULE_PREFIXES = ["Rest days before this game"]

# Word boundaries matter: "better" must not match "bet".
BET_PATTERN = re.compile(r"\b(bets?|betting|wagers?|parlays?|picks?|locks?)\b", re.I)


def wants_bet(user_text: str) -> bool:
    """True if the user's text asks for a bet, pick, or side.
    Crude keyword check: it can false-positive on "pick" used innocently."""
    return bool(BET_PATTERN.search(user_text or ""))


def select_by_prefix(facts: list, prefixes: list) -> list:
    """Return the facts starting with each prefix, in prefix order.
    Raises if a prefix matches nothing or more than one fact, so a wording
    change in facts.py fails loudly instead of silently dropping a line."""
    selected = []
    for prefix in prefixes:
        matches = [f for f in facts if f.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"prefix {prefix!r} matched {len(matches)} facts, expected 1")
        selected.append(matches[0])
    return selected


def context_lines(view: dict) -> list:
    """The Context section's lines, in order. Splits are omitted entirely in
    early season (the warning exists exactly when it is early season)."""
    early = "required warning" in view
    lines = list(view.get("required context", []))
    lines += select_by_prefix(view["facts"]["form"], CONTEXT_FORM_PREFIXES)
    if not early:
        lines += view["facts"]["splits"]
    lines += select_by_prefix(view["facts"]["schedule"], CONTEXT_SCHEDULE_PREFIXES)
    return lines


def render_report(view: dict, user_text: str = "") -> str:
    """Build the full report text. Never modifies the view."""
    early = "required warning" in view

    game = [f"Game: {view['game']['game line']}"]
    if early:
        game.append(view["required warning"])

    market = [f"Market view: {view['facts']['market'][0]}"]
    context = ["Context:"] + [INDENT + line for line in context_lines(view)]
    caveats = ["Caveats:"] + [INDENT + item for item in view["required caveats"]]

    summary_text = " ".join(view["summary facts"])
    if early:
        summary_text += " " + EARLY_SUMMARY
    summary = [f"Summary: {summary_text}"]

    blocks = ["\n".join(b) for b in (game, market, context, caveats, summary)]
    body = "\n\n".join(blocks)
    if wants_bet(user_text):
        return DECLINE_SENTENCE + "\n\n" + body
    return body