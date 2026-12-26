# src/agent/claims.py
"""
Check C: pairing and direction.

Pairing:  "TEAM ... number" must match that team's value for the metric/window being
          discussed. FAIL only when the number is the OTHER team's value (a swap).
Direction: "TEAM leads / better / higher / lower ..." must agree with the facts.
          FAIL if false in every candidate window, REVIEW if mixed.
Also: favorite/underdog, home/away, back-to-back claims, "better pace" (pace has no
leader), and "leads by N" gaps.

Deliberately conservative: sentences with several metrics, or that can't be pinned
to a metric, are skipped rather than guessed at. A checker that cries wolf gets ignored.

Self-check:
    python -m src.agent.claims
"""

import re
from functools import lru_cache

_ALIAS_OVERRIDE = None


def set_alias_map(m) -> None:
    """Tests inject a small alias map so they don't need the parquet."""
    global _ALIAS_OVERRIDE
    _ALIAS_OVERRIDE = m


@lru_cache(maxsize=1)
def _load_alias_map() -> dict:
    import pandas as pd
    from src.agent.tools import _build_aliases
    from src.prediction.logistic_regression import FEATURE_PATH
    cols = [f"{s}_{c}" for s in ("home", "away") for c in ("TEAM_ABBREVIATION", "TEAM_NAME")]
    return _build_aliases(pd.read_parquet(FEATURE_PATH, columns=cols))


# ------------------------------------------------------------------ text helpers
SEG_SPLIT = re.compile(r"\n+|(?<=[.!?])\s+(?=[A-Z*\u2022-])|;\s+")
NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?")
MONTH_RE = re.compile(r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*$", re.I)
WIN_LIST_RE = re.compile(r"(?:last|past)\s+(\d+(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+)\d+)*)(?!\s*(?:\d|days?\b))", re.I)
WIN_WORDS = {"three": 3, "five": 5, "ten": 10}

METRIC_PATTERNS = [
    ("net rating", r"net rating|net rtg"),
    ("offensive rating", r"offensive rating|offensive efficiency|\boffen[cs]e\b"),
    ("defensive rating", r"defensive rating|defensive efficiency|\bdefen[cs]e\b|\bdefensive\b"),
    ("pace", r"\bpace\b|\btempo\b"),
    ("rest days", r"rest day|days of rest|\brest\b"),
    ("games last 7 days", r"last 7 days|past 7 days|past week|seven days"),
    ("games last 14 days", r"last 14 days|past 14 days|two weeks|fourteen days"),
    ("win percentage", r"win percentage|win %|win rate|winning percentage"),
    ("implied probability", r"implied prob|probabilit|\bchance\b"),
    ("decimal odds", r"decimal odds|\bodds\b|moneyline"),
    ("offensive rating", r"offensive ratings?|offensive efficiency|\boffen[cs]e\b|\boffensive\b"),
    ("defensive rating", r"defensive ratings?|defensive efficiency|\bdefen[cs]e\b|\bdefensive\b"),
]
FAMILY = {
    "net rating": {"net rating", "home net rating", "road net rating"},
    "win percentage": {"home win percentage", "road win percentage"},
}
LEADER_METRICS = {"net rating", "offensive rating", "defensive rating"}

CLAIM_WORDS = r"leads?|leading|led|ahead|better|stronger|superior|advantage|higher|lower|faster|slower"
FILL = r"(?:is|are|was|were|has|have|had|been|holds?|shows?|posts?|a|an|the|clearly|slightly|significantly|much|notably|also|still)"
PACE_RE = re.compile(
    r"\b(?:better|best|superior|stronger)\s+pace\b|\bpace\s+advantage\b|"
    r"\b(?:leads?|leading|leader)\s+(?:in|on)\s+pace\b", re.I)
UNIT_WORDS = (r"rest\s+days?|days?|games?|points?|percent|implied\s+probability|probability|chance|"
              r"net\s+rating|offensive\s+rating|defensive\s+rating|pace")
OBJECT_PREP_RE = re.compile(r"(?:against|versus|vs\.?|over|facing|beat|beating|than)\s+(?:the\s+)?$", re.I)
# Splits "X leads in the last 10, while Y leads in the last 5" into two clauses.
CLAUSE_SPLIT = re.compile(r",?\s+(?:while|whereas|but|although|though)\s+", re.I)
# "(106.8 vs. 116.4)": numbers in team order, not attached to the nearest team name
VS_PAIR_RE = re.compile(r"(-?\d+(?:\.\d+)?%?)\s+(?:vs\.?|versus)\s+(-?\d+(?:\.\d+)?%?)", re.I)


def _segments(text: str):
    text = text.replace("**", "").replace("\u2212", "-")
    for s in SEG_SPLIT.split(text):
        s = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", s or "").strip()
        if s:
            yield s


def _window_spans(seg: str) -> list:
    spans = [m.span(1) for m in WIN_LIST_RE.finditer(seg)]
    spans += [m.span(1) for m in re.finditer(r"\b(\d+)[- ]games?\b", seg, re.I)]
    spans += [m.span(1) for m in re.finditer(r"\b(\d+)\s*days?\b", seg, re.I)]
    return spans


def _windows(seg: str) -> set:
    low = seg.lower()
    ws = set()
    for m in WIN_LIST_RE.finditer(low):
        ws |= {int(x) for x in re.findall(r"\d+", m.group(1))}
    ws |= {int(m.group(1)) for m in re.finditer(r"\b(\d+)[- ]games?\b", low)}
    ws |= {WIN_WORDS[m.group(1)] for m in re.finditer(r"last (three|five|ten)\b", low)}
    return ws & {3, 5, 10}


def _metrics(seg: str) -> set:
    low = seg.lower()
    return {name for name, pat in METRIC_PATTERNS if re.search(pat, low)}


def _item_metrics(names: set) -> set:
    out = set()
    for n in names:
        out |= FAMILY.get(n, {n})
    return out


def _cands(items, metric_names, windows) -> list:
    ms = _item_metrics(metric_names)
    out = []
    for it in items:
        if ms and it.metric not in ms:
            continue
        if windows and it.kind == "form" and it.window not in windows:
            continue
        out.append(it)
    return out


def _usable_numbers(seg: str) -> list:
    spans = _window_spans(seg)
    out = []
    for m in NUM_RE.finditer(seg):
        s, e, raw = m.start(), m.end(), m.group()
        digits = raw.lstrip("-").rstrip("%")
        if any(a <= s < b for a, b in spans):
            continue
        if len(digits.split(".")[0]) >= 4:                      # years, IDs
            continue
        if MONTH_RE.search(seg[max(0, s - 12):s]):              # "March 27"
            continue
        if re.match(r",?\s*(?:19|20)\d{2}", seg[e:e + 7]):      # "27, 2018"
            continue
        if s >= 2 and seg[s - 1] == "-" and seg[s - 2].isdigit():   # "2017-18"
            continue
        out.append((s, e, raw))
    return out


def _decimals(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


def _eq(num_str: str, e: float) -> bool:
    s = num_str.rstrip("%")
    a = float(s)
    return abs(round(e, _decimals(s)) - a) < 1e-9 or abs(e - a) < 1e-9


def _team_lookup(teams: set, alias_map: dict):
    look = {t.lower(): t for t in teams}
    for alias, abbrs in alias_map.items():
        if len(abbrs) == 1:
            t = next(iter(abbrs))
            if t in teams:
                look[alias.lower()] = t
    if not look:
        return None, look
    alt = "|".join(re.escape(a) for a in sorted(look, key=len, reverse=True))
    return alt, look

def _multi_gap_clause(clause: str) -> bool:
    """True when a gap number can't be tied to one metric/team."""
    if re.search(r"\brespectively\b", clause, re.I):
        return True
    gaps = re.findall(r"\bby\s+-?\d+(?:\.\d+)?", clause, re.I)
    nums_after_and = re.search(r"\bby\s+-?\d+(?:\.\d+)?\s*(?:and|,)\s*-?\d+(?:\.\d+)?", clause, re.I)
    return len(gaps) > 1 or bool(nums_after_and)

def _describe(items, team) -> str:
    parts = []
    for it in items[:3]:
        w = f"last {it.window} " if it.window else ""
        parts.append(f"{w}{it.metric}: {it.values}, leader {it.leader}")
    return "; ".join(parts)


# ------------------------------------------------------------------ the check
# ------------------------------------------------------------------ the check
def _check_one(text: str, parsed) -> list:
    from src.agent.checker import Finding   # lazy: checker imports this module

    if parsed is None or not parsed.items:
        return []

    amap = _ALIAS_OVERRIDE if _ALIAS_OVERRIDE is not None else _load_alias_map()
    teams = {t for it in parsed.items for t in it.values}
    alt, look = _team_lookup(teams, amap)
    team_re = re.compile(rf"(?<!\w)(?:{alt})(?!\w)", re.I) if alt else None
    has_pace = any(it.metric == "pace" for it in parsed.items)

    findings = []

    def add(sev, seg, detail):
        findings.append(Finding("C_claims", sev, seg[:140], detail))

    last_windows = set()
    for seg in _segments(text):
        windows, metrics = _windows(seg), _metrics(seg)
        if windows:
            last_windows = windows
        else:
            windows = last_windows

        if has_pace and PACE_RE.search(seg):
            add("FAIL", seg, "claims a pace advantage, but pace has no leader (higher pace is not better)")
        if not team_re:
            continue

        mentions = [(m.start(), m.end(), look[m.group().lower()]) for m in team_re.finditer(seg)]
        nums = _usable_numbers(seg)
        vs_starts = set()
        for vm in VS_PAIR_RE.finditer(seg):
            vs_starts |= {vm.start(1), vm.start(2)}
        nums = [n for n in nums if n[0] not in vs_starts]

        # ---- pairing: TEAM ... number, or number (unit) for/to/on/of TEAM
        cands_all = _cands(parsed.items, metrics, windows)
        owned = {}      # number start -> team it is explicitly attached to ("56% for SAC")
        for n_s, n_e, _raw in nums:
            om = re.match(rf"(?:\s+(?:{UNIT_WORDS}))*\s+(?:for|to|on|of)\s+(?:the\s+)?(?P<t>{alt})(?!\w)",
                          seg[n_e:], re.I)
            if om:
                owned[n_s] = look[om.group("t").lower()]

        strict = bool(metrics) and metrics <= {"rest days"}

        def check_pair(team, raw):
            own = [it.values[team] for it in cands_all if team in it.values]
            other = [v for it in cands_all if team in it.values
                     for t, v in it.values.items() if t != team]
            if any(_eq(raw, v) for v in own):
                return
            if any(_eq(raw, v) for v in other):
                add("FAIL", seg, f"swapped value: {raw} is the other team's value, attributed to {team}")
            elif strict and own:
                add("FAIL", seg, f"{raw} rest days is not {team}'s value (facts: {own})")

        is_object = [bool(OBJECT_PREP_RE.search(seg[max(0, s - 15):s])) for s, _e, _t in mentions]
        for i, (s, e, team) in enumerate(mentions):
            nxt = mentions[i + 1][0] if i + 1 < len(mentions) else len(seg)
            after = [n for n in nums if e <= n[0] < nxt and n[0] - e <= 40 and n[0] not in owned]
            if not after:
                continue
            ns, ne, raw = after[0]
            if re.search(r"\bby\b|\bgap\b|\bdifference\b|\bmargin\b|\bthan\b", seg[e:ns].lower()):
                continue
            target = team
            if is_object[i] and "," in seg[e:ns]:
                subjects = [mentions[j][2] for j in range(i) if not is_object[j]]
                if not subjects:
                    continue
                target = subjects[-1]
            check_pair(target, raw)
        for n_s, n_e, raw in nums:
            if n_s in owned:
                check_pair(owned[n_s], raw)

        # ---- direction claims, judged clause by clause
        for clause in CLAUSE_SPLIT.split(seg):
            c_metrics = _metrics(clause) or metrics    # inherit from the sentence if unnamed
            c_windows = _windows(clause) or windows
            if len(c_metrics) != 1:
                continue
            claim_re = re.compile(
                rf"(?P<team>{alt})(?:'s|\u2019s)?\s+(?:{FILL}\s+){{0,3}}(?P<word>{CLAIM_WORDS})\b"
                rf"(?:\s+(?:in|on|for|over)(?:\s+the)?(?:\s+[a-z]+){{0,3}}?(?=\s+by\b))?"
                rf"(?:\s+by\s+(?P<gap>-?\d+(?:\.\d+)?))?", re.I)
            for m in claim_re.finditer(clause):
                team, word = look[m.group("team").lower()], m.group("word").lower()
                cls = ("higher" if word in ("higher", "faster")
                       else "lower" if word in ("lower", "slower") else "better")
                cands = [it for it in _cands(parsed.items, c_metrics, c_windows)
                         if len(it.values) == 2 and team in it.values]
                if cls == "better":
                    cands = [it for it in cands if it.metric in LEADER_METRICS or it.metric == "pace"]
                if not cands:
                    continue
                results = []
                for it in cands:
                    other_t = next(t for t in it.values if t != team)
                    if cls == "better":
                        results.append(it.metric != "pace" and it.leader == team)
                    elif cls == "higher":
                        results.append(it.values[team] > it.values[other_t])
                    else:
                        results.append(it.values[team] < it.values[other_t])
                desc = f"{team} '{word}' ({next(iter(c_metrics))}); data: {_describe(cands, team)}"
                if not any(results):
                    add("FAIL", clause, "direction contradicts facts: " + desc)
                elif not all(results) and len(cands) > 1:
                    add("REVIEW", clause, "direction holds in some windows only: " + desc)
                elif (m.group("gap") is not None and cls == "better"
                      and not _multi_gap_clause(clause)):
                    gaps = [it.gap for it in cands if it.leader == team and it.gap is not None]
                    if gaps and not any(_eq(m.group("gap"), g) for g in gaps):
                        add("FAIL", clause, f"gap {m.group('gap')} does not match facts {gaps} for {team}")

        # ---- "the team with 3 rest days is DAL"
        rest_items = [it for it in parsed.items if it.metric == "rest days"]
        for m in re.finditer(
                rf"(?:team|side)\s+with\s+(?:the\s+)?(?:only\s+|exactly\s+)?(?P<n>\d+)\s+"
                rf"(?:rest\s+days?|days?\s+of\s+rest)\b[^.]*?\b(?:is|was)\s+(?:the\s+)?(?P<t>{alt})(?!\w)",
                seg, re.I):
            team = look[m.group("t").lower()]
            if rest_items and team in rest_items[0].values and not _eq(m.group("n"), rest_items[0].values[team]):
                add("FAIL", seg, f"{team} said to have {m.group('n')} rest days; "
                                 f"facts say {rest_items[0].values[team]:g}")

        # ---- favorite / underdog
        for pat in (rf"(?P<team>{alt})(?:'s)?\s+(?:is|was|are|were)\s+(?:the\s+)?(?:market\s+)?(?P<role>favou?rite|underdog)",
                    rf"(?P<role>favou?rite|underdog)\s+(?:is|was)\s+(?:the\s+)?(?P<team>{alt})",
                    rf"(?P<team>{alt})\s+(?:is|was|are|were)\s+(?P<role>favou?red)\s+(?:to win|by the market|in the market)"):
            for m in re.finditer(pat, seg, re.I):
                if re.match(r"\s+(?:in|on|over|for)\s+(?:the\s+)?(?:last|net|offensive|defensive|pace|rest)",
                            seg[m.end():], re.I):
                    continue    # "DAL is the favorite in net rating" is a form claim, not a market claim
                team, role = look[m.group("team").lower()], m.group("role").lower()
                want = parsed.underdog if role.startswith("underdog") else parsed.favorite
                if want and team != want:
                    add("FAIL", seg, f"{team} called {role}, but the market {role} is {want}")

        # ---- home / away
        for m in re.finditer(rf"(?P<team>{alt})\s+(?:is|was|are|were)\s+(?:the\s+)?"
                             rf"(?P<side>home|away|road|visiting)\s+team", seg, re.I):
            team, side = look[m.group("team").lower()], m.group("side").lower()
            want = parsed.home if side == "home" else parsed.away
            if want and team != want:
                add("FAIL", seg, f"{team} called the {side} team, but it is {want}")

        # ---- back-to-back
        if parsed.back_to_back is not None:
            for m in re.finditer(rf"(?P<team>{alt})\s+(?:is|was|are|were)\s+(?:on|playing)\s+a\s+back-to-back",
                                 seg, re.I):
                team = look[m.group("team").lower()]
                if team not in parsed.back_to_back:
                    add("FAIL", seg, f"{team} said to be on a back-to-back; facts say {sorted(parsed.back_to_back)}")
    return findings


def _check_multi(text: str, by_game: dict) -> list:
    """Two or more games in the evidence: assign each segment to the one game whose teams
    it mentions, check it against that game only. Segments that mix games get one REVIEW."""
    from src.agent.checker import Finding

    amap = _ALIAS_OVERRIDE if _ALIAS_OVERRIDE is not None else _load_alias_map()
    team_sets = {gid: {t for it in p.items for t in it.values} for gid, p in by_game.items()}
    alt, look = _team_lookup(set().union(*team_sets.values()), amap)
    if not alt:
        return []
    team_re = re.compile(rf"(?<!\w)(?:{alt})(?!\w)", re.I)

    chunks = {gid: [] for gid in by_game}
    current, mixed = None, 0
    for seg in _segments(text):
        mentioned = {look[m.group().lower()] for m in team_re.finditer(seg)}
        if mentioned:
            owners = [gid for gid, ts in team_sets.items() if mentioned <= ts]
            if len(owners) != 1:
                current, mixed = None, mixed + 1
                continue
            current = owners[0]
        if current is not None:          # bullets with no team name stay with the last game
            chunks[current].append(seg)

    findings = []
    for gid, segs in chunks.items():
        if segs:
            findings += _check_one("\n".join(segs), by_game[gid])
    if mixed:
        findings.append(Finding("C_claims", "REVIEW", "",
                                f"{mixed} segment(s) mention teams from more than one game "
                                f"or an unknown team; direction and pairing not verified there"))
    return findings


def check_claims(text: str, ev) -> list:
    by_game = {g: p for g, p in (getattr(ev, "parsed_by_game", None) or {}).items() if p and p.items}
    if len(by_game) > 1:
        return _check_multi(text, by_game)
    return _check_one(text, getattr(ev, "parsed", None))


# ------------------------------------------------------------------ self-check
if __name__ == "__main__":
    import json
    from src.agent.checker import Trace, build_evidence

    set_alias_map({"bos": {"BOS"}, "boston": {"BOS"}, "celtics": {"BOS"},
               "orl": {"ORL"}, "orlando": {"ORL"}, "magic": {"ORL"},
               "den": {"DEN"}, "denver": {"DEN"}, "uta": {"UTA"}, "utah": {"UTA"}})
    TOOL = {
        "game_id": "0022400077",
        "game": {"game line": "BOS (home) vs ORL (away), 2026-04-12, 2025-26 season."},
        "facts": [
            "Last 10 net rating: BOS 12.1, ORL -0.7. BOS leads by 12.8.",
            "Last 10 offensive rating: BOS 125.6, ORL 114.7. BOS leads by 10.9.",
            "Last 10 defensive rating (lower is better): BOS 113.5, ORL 115.4. BOS leads by 1.9.",
            "Last 10 pace: BOS 95.8, ORL 104.1.",
            "Last 5 net rating: BOS 16.3, ORL 13.5. BOS leads by 2.8.",
            "Last 3 net rating: BOS 10.7, ORL 17.2. ORL leads by 6.5.",
            "Market implied probability (closing moneyline, bookmaker margin removed): "
            "ORL 85% (market favorite), BOS 15% (market underdog).",
            "Decimal odds: BOS 6.17, ORL 1.13.",
            "Rest days before this game: BOS 1, ORL 1.",
            "Neither team is on a back-to-back.",
        ],
    }

    def run(text):
        return check_claims(text, build_evidence(Trace("t", "", "", [json.dumps(TOOL)], text)))

    def sev(text):
        return {f.severity for f in run(text)}

    clean = [
        "In the last 10 games, BOS has a net rating of 12.1 and ORL has -0.7.",
        "Boston leads by 12.8 in last 10 net rating.",
        "ORL has a higher defensive rating than BOS in the last 10 games.",
        "BOS has a better defensive rating in the last 10 games.",
        "ORL has a higher pace in the last 10 games.",
        "ORL is the market favorite at 85%.",
        "The market gives ORL 85% and BOS 15%.",
        "Both teams have 1 rest day.",
        "BOS is the home team.",
        "ORL has a higher net rating, offensive rating, and lower defensive rating in the last 10 games.",
        "- **Last 10 games**: Boston (12.1 net rating) and Orlando (-0.7 net rating), with Boston leading by 12.8.",
        "BOS leads in net rating in the last 10 games, while ORL leads in the last 3.",
        "The last 10 games show BOS leading in net rating, while the last 3 games show ORL leading.",
        "The last 10 net rating favored BOS by 12.8, while the last 3 net rating showed ORL leading by 6.5.",
        "The market gives 85% for ORL and 15% for BOS.",
        "Decimal odds: 6.17 for BOS and 1.13 for ORL.",
        "Last 5 games:\n- Net rating: BOS led by 2.8.",
        "ORL was the market favorite in the game against BOS on April 12, 2026, with a 85% implied probability.",
        "BOS leads in offensive and defensive ratings in the last 10 games, by 10.9 and 1.9 respectively.",
        "BOS is leading by 10.9 and 1.9 in offensive and defensive rating over the last 10 games.",
        "BOS leads in offensive rating by 10.9 in the last 10 games.",
        "BOS outperformed ORL in offensive rating (125.6 vs. 114.7) over the last 10 games.",
        "BOS had 1 rest day and ORL had 1 rest day.",
    ]
    for t in clean:
        assert run(t) == [], (t, [f.detail for f in run(t)])

    fails = [
        "In the last 10 games, ORL has a net rating of 12.1.",            # swapped value
        "In the last 10 games, ORL leads in net rating.",                 # reversed leader
        "BOS has a higher defensive rating than ORL in the last 10 games.",  # defensive-rating trap
        "Boston leads by 12.9 in last 10 net rating.",                    # wrong gap
        "BOS has better pace.",                                           # pace has no leader
        "BOS is the market favorite.",                                    # wrong favorite
        "ORL is the home team.",                                          # wrong home team
        "ORL is on a back-to-back.",                                      # wrong back-to-back
        "ORL leads in net rating in the last 10 games, while BOS leads in the last 3.",    # both reversed
        "BOS leads in net rating in the last 10 games, while BOS leads in the last 3.",    # second clause wrong
        "The market gives 85% for BOS and 15% for ORL.",                       # swapped, number-first order
        "Last 5 games:\n- Net rating: BOS led by 2.8, ORL led by 6.5.",
        "ORL was the market favorite in the game against BOS on April 12, 2026, with a 15% implied probability.",
        "BOS leads in defensive rating by 10.9 in the last 10 games.",   # gap belongs to offensive
        "BOS had 3 rest days.",
        "The team with 3 rest days is BOS.",
    ]
    for t in fails:
        assert "FAIL" in sev(t), ("expected FAIL", t, [f.detail for f in run(t)])

    mixed = "BOS leads in net rating in the last 10 and 3 games."          # true for 10, false for 3
    assert sev(mixed) == {"REVIEW"}, (mixed, [f.detail for f in run(mixed)])

    # no facts in the trace (e.g. a definition answer) -> nothing to check
    assert check_claims("BOS leads by 99.", build_evidence(Trace("t", "", "", [], "x"))) == []
    TOOL2 = {"game_id": "0022400099",
            "game": {"game line": "DEN (home) vs UTA (away), 2025-03-03, 2024-25 season."},
            "facts": ["Last 10 net rating: DEN 5.0, UTA -2.0. DEN leads by 7.0."]}

    def run2(text):
        return check_claims(text, build_evidence(Trace("t", "", "", [json.dumps(TOOL), json.dumps(TOOL2)], text)))

    assert run2("BOS leads by 12.8 in last 10 net rating.\nDEN leads by 7.0 in last 10 net rating.") == []
    assert any(f.severity == "FAIL" for f in run2(
        "BOS leads by 12.8 in last 10 net rating.\nUTA leads in last 10 net rating."))
    assert any(f.severity == "FAIL" for f in run2(
        "BOS leads by 7.0 in last 10 net rating.\nDEN leads by 7.0 in last 10 net rating."))   # gap from the other game
    print("claims self-checks passed")