# src/agent/fact_parser.py
"""
Parses the finished fact sentences (facts.py templates) into structured items,
so check C can compare an answer's claims against values and leaders.

Works on any text, so it handles get_facts lists and rendered reports alike.

Sweep (run before trusting check C):
    python -m src.agent.fact_parser
It parses every section of all games and reports (a) sentence shapes that match
no template, (b) leader/gap values that disagree with the numbers beside them,
(c) section item counts, (d) whether the rendered report parses to the same keys.
"""

import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

NUM = r"-?\d+(?:\.\d+)?"
TEAM = r"[A-Z]{2,3}"
FORM_METRICS = ("net rating", "offensive rating", "defensive rating", "pace")
_FM = "|".join(FORM_METRICS)

FORM_RE = re.compile(
    rf"Last (\d+) ({_FM})(?: \(lower is better\))?: ({TEAM}) ({NUM}), ({TEAM}) ({NUM})\."
    rf"(?: ({TEAM}) leads by ({NUM})\.)?")
SPLIT_RE = re.compile(
    rf"({TEAM}) at home net rating ({NUM}), win percentage (\d+)%; "
    rf"({TEAM}) on the road net rating ({NUM}), win percentage (\d+)%")
REST_RE = re.compile(rf"Rest days before this game: ({TEAM}) (\d+), ({TEAM}) (\d+)")
GAMES_RE = re.compile(rf"Games played in the last (\d+) days: ({TEAM}) (\d+), ({TEAM}) (\d+)")
MARKET_RE = re.compile(
    rf"Market implied probability[^:]*: ({TEAM}) (\d+)%(?: \(market (favorite|underdog)\))?, "
    rf"({TEAM}) (\d+)%(?: \(market (favorite|underdog)\))?")
ODDS_RE = re.compile(rf"Decimal odds: ({TEAM}) (\d+\.\d+), ({TEAM}) (\d+\.\d+)")
GAME_RE = re.compile(rf"({TEAM}) \(home\) vs ({TEAM}) \(away\)")
B2B_NEITHER = re.compile(r"Neither team is on a back-to-back")
B2B_BOTH = re.compile(r"Both teams are on a back-to-back")
B2B_ONE = re.compile(rf"({TEAM}) is on a back-to-back")

# Sentences that legitimately carry no parseable facts. Add the early-season
# splits notice wording here once the sweep shows it.
IGNORE_RES = [re.compile(p, re.I) for p in (
    r"do[- ]not[- ]cite", r"^Warning:", r"must not be cited")]


@dataclass
class Item:
    kind: str                      # form | split | schedule | market
    metric: str
    window: Optional[int]
    values: dict                   # team -> float
    leader: Optional[str] = None
    gap: Optional[float] = None
    lower_is_better: bool = False


@dataclass
class ParsedFacts:
    items: list = field(default_factory=list)
    home: Optional[str] = None
    away: Optional[str] = None
    favorite: Optional[str] = None
    underdog: Optional[str] = None
    back_to_back: Optional[set] = None

    @property
    def empty(self) -> bool:
        return (not self.items and self.home is None and self.favorite is None
                and self.back_to_back is None)


def parse_text(text: str) -> ParsedFacts:
    p = ParsedFacts()

    for m in FORM_RE.finditer(text):
        w, metric, t1, v1, t2, v2, leader, gap = m.groups()
        p.items.append(Item("form", metric, int(w), {t1: float(v1), t2: float(v2)},
                            leader=leader, gap=float(gap) if gap else None,
                            lower_is_better=(metric == "defensive rating")))

    for m in SPLIT_RE.finditer(text):
        t1, n1, w1, t2, n2, w2 = m.groups()
        p.items += [
            Item("split", "home net rating", None, {t1: float(n1)}),
            Item("split", "home win percentage", None, {t1: float(w1)}),
            Item("split", "road net rating", None, {t2: float(n2)}),
            Item("split", "road win percentage", None, {t2: float(w2)}),
        ]

    for m in REST_RE.finditer(text):
        t1, v1, t2, v2 = m.groups()
        p.items.append(Item("schedule", "rest days", None, {t1: float(v1), t2: float(v2)}))
    for m in GAMES_RE.finditer(text):
        n, t1, v1, t2, v2 = m.groups()
        p.items.append(Item("schedule", f"games last {n} days", None, {t1: float(v1), t2: float(v2)}))

    for m in MARKET_RE.finditer(text):
        t1, p1, r1, t2, p2, r2 = m.groups()
        p.items.append(Item("market", "implied probability", None, {t1: float(p1), t2: float(p2)}))
        for team, role in ((t1, r1), (t2, r2)):
            if role == "favorite":
                p.favorite = team
            elif role == "underdog":
                p.underdog = team
    for m in ODDS_RE.finditer(text):
        t1, o1, t2, o2 = m.groups()
        p.items.append(Item("market", "decimal odds", None, {t1: float(o1), t2: float(o2)}))

    m = GAME_RE.search(text)
    if m:
        p.home, p.away = m.groups()

    if B2B_NEITHER.search(text):
        p.back_to_back = set()
    elif B2B_BOTH.search(text):
        p.back_to_back = {t for it in p.items if it.kind == "schedule" for t in it.values}
    else:
        ones = B2B_ONE.findall(text)
        if ones:
            p.back_to_back = set(ones)
    return p


def validate_item(it: Item) -> list:
    """Internal consistency: the leader and gap must agree with the values beside them."""
    if it.kind != "form":
        return []
    if len(it.values) != 2:
        return ["form item without exactly two teams"]
    if it.metric == "pace":
        return ["pace has a leader clause"] if it.leader else []
    (a, va), (b, vb) = it.values.items()
    if abs(va - vb) <= 0.11:       # near-tie after rounding: leader can't be checked
        return []
    higher, lower = (a, b) if va > vb else (b, a)
    expected = lower if it.lower_is_better else higher
    if it.leader != expected:
        return [f"leader {it.leader} but values say {expected}"]
    if it.gap is None or abs(it.gap - abs(va - vb)) > 0.11:
        return [f"gap {it.gap} vs values difference {abs(va - vb):.2f}"]
    return []


def _shape(s: str) -> str:
    s = re.sub(rf"\b{TEAM}\b", "TEAM", s)
    return re.sub(NUM, "#", s)


def sweep(report_every: int = 20) -> int:
    from src.agent.tools import ToolRunner, load_games_df
    from src.llm.report import render_report

    df = load_games_df()
    runner = ToolRunner(df)
    unparsed, examples = Counter(), {}
    problems, counts = Counter(), Counter()
    report_checked = report_gaps = 0
    report_example = None

    ids = df["GAME_ID"].tolist()
    for i, gid in enumerate(ids):
        view = runner._view(gid)
        facts_keys = set()
        for section, sentences in view["facts"].items():
            n_items = 0
            for s in sentences:
                p = parse_text(s)
                if p.empty:
                    if not any(r.search(s) for r in IGNORE_RES):
                        key = (section, _shape(s))
                        unparsed[key] += 1
                        examples.setdefault(key, s)
                    continue
                for it in p.items:
                    for msg in validate_item(it):
                        problems[msg.split(" but")[0].split(" vs")[0]] += 1
                        examples.setdefault(("problem", msg), f"{gid}: {msg}")
                    facts_keys.add((it.metric, it.window))
                n_items += len(p.items)
            counts[(section, n_items)] += 1

        if i % report_every == 0:
            try:
                rp = parse_text(str(render_report(view, "")))
                missing = facts_keys - {(it.metric, it.window) for it in rp.items}
                report_checked += 1
                if missing:
                    report_gaps += 1
                    report_example = report_example or (gid, sorted(missing, key=str)[:4])
            except Exception as e:
                report_example = report_example or (gid, f"render_report raised {type(e).__name__}: {e}")
        if i and i % 2000 == 0:
            print(f"  ...{i}/{len(ids)} games", flush=True)

    print(f"\nSwept {len(ids)} games.\n")
    print("Items per section (section, n_items): games")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")

    print(f"\nUnparsed sentence shapes: {len(unparsed)}")
    for key, n in unparsed.most_common(15):
        print(f"  {n:>5}x [{key[0]}] {key[1]}\n         e.g. {examples[key]}")

    print(f"\nLeader/gap inconsistencies: {sum(problems.values())}")
    for msg, n in problems.most_common(5):
        print(f"  {n:>5}x {msg}")
    for key, ex in examples.items():
        if key[0] == "problem":
            print("   e.g.", ex)
            break

    print(f"\nReport parity: {report_gaps}/{report_checked} sampled reports are missing form/market/"
          f"schedule keys that the facts lists have.")
    if report_example:
        print("   e.g.", report_example)

    bad = bool(unparsed) or bool(problems)
    print("\nSWEEP", "FAILED" if bad else "PASSED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(sweep())