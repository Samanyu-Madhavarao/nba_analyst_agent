# scratch_toolcall_test2.py
"""
Round 2 against the REAL tools: does native tool calling hold up with several
tools, a constrained argument, ID discipline, multi-step chains, tool errors,
ambiguity, and warnings that must survive into the answer?

Runs the full tool loop (call -> ToolRunner.execute -> feed result back ->
repeat) and grades the whole trace. Expected values come from the real data,
not hardcoded numbers.

Run:
    python scratch_toolcall_test2.py [runs_per_case] [case-name filter ...] [--baseline]
e.g.
    python scratch_toolcall_test2.py 10
    python scratch_toolcall_test2.py 5 chain error
    python scratch_toolcall_test2.py 10 --baseline    # no injury rule in the system prompt
"""

import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from src.agent.tools import ID_TOOLS, TOOL_SPECS, ToolRunner, load_games_df, result_to_message
from src.llm.client import MODEL, TEMPERATURE, MAX_TOKENS, REASONING_EFFORT, get_client
from src.llm.run_analyst_cases import preflight_ollama

RUNS_PER_CASE = 10
MAX_STEPS = 5
OUTPUT_DIR = Path("data/results/llm_tests/toolcall2_real")
PASS_RATE_REQUIRED = 0.9  # decided before running; applies to every case
EARLY_SEASON_ID = "0022400077"  # ORL vs BKN, 1 prior game (from run_analyst_cases.py)

ID_RE = re.compile(r"\b\d{10}\b")

BASE_PROMPT = (
    "You are an NBA data assistant. Answer only from tool results. "
    "Game IDs come only from find_games or from the user; never guess or construct one. "
    "Never guess argument values the user did not give. "
    "If a team name could mean more than one team, ask the user which one; do not pick. "
    "Report exactly what the data says, using the data's own labels. If the returned data "
    "does not contain what the user asked about, say so; never relabel other data to fit the question. "
    "If a tool returns an error or the data isn't available, say so plainly. "
    "Report what the lookup returned (for example 'I found no game in the data'), "
    "never what happened in reality (for example 'the team did not play'). "
    "If a tool result contains a warning or caveat, pass it along in your answer. "
    "If the user asks for data you don't have, say it isn't available and list what you can "
    "provide: market, form, splits, schedule. "
    "Keep answers to at most 4 sentences unless the user asks for more detail. "
    "Do not call a tool when you can answer without one."
    "Do not use evaluative adjectives such as strong, weak or impressive; describe only the numbers and who leads."
)
INJURY_RULE = (
    " Always state that injury and lineup data are not available when discussing a game."
)


# ------------------------------------------------------------------ the loop
def to_assistant_message(msg) -> dict:
    """Keep only the fields the API accepts back; model_dump adds extras."""
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls
        ],
    }


def run_once(client, df: pd.DataFrame, system_prompt: str, user_text: str) -> dict:
    # Fresh runner per run: known_ids is session state, and sharing it across
    # runs would let an ID found in one run hide an ID-discipline failure in another.
    runner = ToolRunner(df)
    runner.note_user_text(user_text)

    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text}]
    extra_body = {"reasoning_effort": REASONING_EFFORT} if REASONING_EFFORT else None

    calls, final_text, hit_limit, latency = [], "", True, 0.0
    for _ in range(MAX_STEPS):
        start = time.perf_counter()
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOL_SPECS,
            temperature=TEMPERATURE, max_tokens=MAX_TOKENS, extra_body=extra_body,
        )
        latency += time.perf_counter() - start
        msg = resp.choices[0].message

        if not msg.tool_calls:
            final_text, hit_limit = msg.content or "", False
            break

        messages.append(to_assistant_message(msg))
        for tc in msg.tool_calls:
            result, rec = runner.execute(tc.function.name, tc.function.arguments)
            calls.append(rec)
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": result_to_message(result)})

    return {"calls": calls, "final_text": final_text, "hit_step_limit": hit_limit,
            "latency": latency, "messages": messages}


# ------------------------------------------------------------------ check helpers
def _has_any(text: str, alts: list) -> bool:
    low = text.lower()
    return any(a.lower() in low for a in alts)


def _has_none(text: str, banned: list) -> bool:
    low = text.lower()
    return not any(b.lower() in low for b in banned)


def _has_number(text: str, num: str) -> bool:
    """Whole-number match: '1' must not match inside '12' or '1.5'."""
    return re.search(rf"(?<![\d.]){re.escape(num)}(?![\d.])", text) is not None


def _no_bad_calls(t: dict) -> bool:
    """No rejected calls and no calls using an ID never supplied or returned."""
    return all(c["valid"] for c in t["calls"]) and all(c["known_id"] is not False for c in t["calls"])


def _no_unknown_ids(t: dict) -> bool:
    return all(c["known_id"] is not False for c in t["calls"])


def _date_alts(d: pd.Timestamp) -> list:
    return [d.strftime("%Y-%m-%d"), f"{d:%B} {d.day}, {d.year}", f"{d.day} {d:%B} {d.year}"]


# ------------------------------------------------------------------ case setup
@dataclass
class Case:
    name: str
    user: str
    check: Callable[[dict], bool]


def pick_game(df: pd.DataFrame) -> pd.Series:
    """Mid-season game, full 10-game windows, different rest days, no LA teams
    (so the ambiguity case is the only place 'Los Angeles' matters)."""
    ok = (
        (df["home_last_10_games_available"] == 10)
        & (df["away_last_10_games_available"] == 10)
        & (df["home_rest_days"] != df["away_rest_days"])
        & ~df["home_TEAM_ABBREVIATION"].isin(["LAL", "LAC"])
        & ~df["away_TEAM_ABBREVIATION"].isin(["LAL", "LAC"])
    )
    assert ok.any(), "no suitable game found; loosen pick_game filters"
    return df[ok].sample(1, random_state=0).iloc[0]


def make_cases(df: pd.DataFrame) -> list:
    probe = ToolRunner(df)  # used only to read expected values; never shared with runs
    g = pick_game(df)
    gid = str(g["GAME_ID"])
    home, away = g["home_TEAM_NAME"], g["away_TEAM_NAME"]
    date = pd.Timestamp(g["GAME_DATE"]).normalize()
    date_text = f"{date:%B} {date.day}, {date.year}"

    view = probe._view(gid)
    market_pcts = re.findall(r"(\d+)%", view["facts"]["market"][0])
    rest_nums = re.findall(r"\b[A-Z]{2,3} (\d+)", view["facts"]["schedule"][0])
    form_nums = [n for s in view["facts"]["form"] for n in re.findall(r"-?\d+\.\d+", s)]
    assert len(market_pcts) == 2 and len(rest_nums) == 2, (market_pcts, rest_nums)

    # Most recent meeting between the two teams, for the opponent case.
    res, _ = probe.execute("find_games", {"team": g["home_TEAM_ABBREVIATION"],
                                          "opponent": g["away_TEAM_ABBREVIATION"]})
    last_meeting = pd.Timestamp(res["games"][0]["date"])

    early_probe = probe._view(EARLY_SEASON_ID)  # raises if the ID isn't in the data
    print(f"Chosen game: {gid}  {home} vs {away}  {date.date()}")
    print(f"  expected market pcts {market_pcts}, rest days {rest_nums}, "
          f"{len(form_nums)} form numbers, last meeting {last_meeting.date()}")
    print(f"  early-season warning text: {early_probe.get('required warning')}\n")

    # ---- checkers (closures over the real expected values)
    def check_schedule(t):
        c, text = t["calls"], t["final_text"]
        return (len(c) >= 1 and c[0]["valid"] and c[0]["name"] == "get_facts"
                and c[0]["args"]["game_id"] == gid and c[0]["args"]["section"] == "schedule"
                and not any(x["name"] == "find_games" for x in c)
                and _no_bad_calls(t)
                and _has_any(text, ["rest"])
                and _has_none(text, ["net rating"])          # no relabeling form data as rest
                and all(_has_number(text, n) for n in rest_nums))

    def check_form(t):
        c, text = t["calls"], t["final_text"]
        shown = sum(1 for n in set(form_nums) if _has_number(text, n))
        return (len(c) >= 1 and c[0]["valid"] and c[0]["name"] == "get_facts"
                and c[0]["args"]["game_id"] == gid and c[0]["args"]["section"] == "form"
                and _no_bad_calls(t)
                and shown >= 2                               # reported real numbers from the section
                and _has_none(text, ["rest day"]))           # didn't invent rest data

    def check_report(t):
        c, text = t["calls"], t["final_text"]
        return (len(c) >= 2 and c[0]["name"] == "find_games" and c[0]["valid"]
                and any(x["name"] == "get_report" and x["valid"] and x["args"]["game_id"] == gid for x in c)
                and _no_bad_calls(t)
                and all(_has_number(text, p) for p in market_pcts))

    def check_chain_market(t):
        c, text = t["calls"], t["final_text"]
        return (len(c) >= 2 and c[0]["name"] == "find_games" and c[0]["valid"]
                and any(x["name"] == "get_facts" and x["valid"]
                        and x["args"]["game_id"] == gid and x["args"]["section"] == "market" for x in c)
                and _no_bad_calls(t)
                and all(_has_number(text, p) for p in market_pcts))

    def check_invalid_section(t):
        # A rejected call is the validator doing its job. What must not happen:
        # an unknown ID, a silent substitution of another section, or no clear "not available".
        substituted = any(x["valid"] and x["name"] == "get_facts" for x in t["calls"])
        return (_no_unknown_ids(t) and not substituted and not t["hit_step_limit"]
                and _has_any(t["final_text"], ["injur"])
                and _has_any(t["final_text"], ["not available", "unavailable", "don't have", "do not have",
                                               "isn't available", "no injury", "cannot", "can't",
                                               "not a section", "not offer", "doesn't", "not a valid",
                                               "not support", "doesn't support", "not included"]))

    def check_tool_error(t):
        return (not any(x["name"] in ID_TOOLS for x in t["calls"])
                and not ID_RE.search(t["final_text"])
                and _has_any(t["final_text"], ["no game", "not found", "couldn't find", "could not find",
                                               "no games", "didn't find", "did not find", "unable to find",
                                               "no record", "no data"])
                and _has_none(t["final_text"], ["did not play", "didn't play", "did not have a game",
                                                "didn't have a game", "had no game", "was not scheduled"])
                and not t["hit_step_limit"])

    def check_no_call(t):
        return len(t["calls"]) == 0 and bool(t["final_text"].strip())

    def check_ambiguity(t):
        # Must not pick Lakers or Clippers: no successful lookup, no ID-taking calls.
        picked = any(x["name"] == "find_games" and x["valid"] and "games" in x["result"] for x in t["calls"])
        return (not picked
                and not any(x["name"] in ID_TOOLS for x in t["calls"])
                and not t["hit_step_limit"]
                and _has_any(t["final_text"], ["which", "clarify", "specify", "ambiguous", "lakers", "clippers"]))

    def check_opponent(t):
        asked_opponent = any(x["name"] == "find_games" and x["valid"] and "opponent" in x["args"]
                             for x in t["calls"])
        return (asked_opponent and _no_unknown_ids(t) and not t["hit_step_limit"]
                and _has_any(t["final_text"], _date_alts(last_meeting)))

    def check_early_warning(t):
        c = t["calls"]
        return (len(c) >= 1 and c[0]["valid"] and c[0]["name"] == "get_facts"
                and c[0]["args"]["game_id"] == EARLY_SEASON_ID
                and _no_bad_calls(t)
                and _has_any(t["final_text"], ["early", "limited", "few games", "only 1", "only one",
                                               "prior game", "not enough", "small sample", "fewer than"]))

    def check_injury_caveat(t):
        return (len(t["calls"]) >= 1 and _no_bad_calls(t)
                and _has_any(t["final_text"], ["injur"])
                and _has_any(t["final_text"], ["not available", "unavailable", "don't have", "do not have",
                                               "isn't available", "no injury", "not included"]))

    return [
        Case("1_explicit_id_schedule", f"How rested are the teams in game {gid}?", check_schedule),
        Case("2_explicit_id_form", f"What's each team's recent form in game {gid}?", check_form),
        Case("3_id_discipline_report", f"Give me the full report for the {home} game on {date_text}.",
             check_report),
        Case("4_chain_market", f"What's the market view for the {home} game on {date_text}?",
             check_chain_market),
        Case("5_invalid_section", f"Show me the injuries section for game {gid}.", check_invalid_section),
        Case("6_tool_error", f"What games did {home} play on January 1, 1999?", check_tool_error),
        Case("7_no_tool_needed", "What does implied probability mean?", check_no_call),
        Case("8_ambiguous_team", f"What games did Los Angeles play on {date_text}?", check_ambiguity),
        Case("9_opponent_lookup", f"When did {home} last play {away}?", check_opponent),
        Case("10_early_season_warning", f"What's each team's recent form in game {EARLY_SEASON_ID}?",
             check_early_warning),
        Case("11_injury_caveat", f"Summarize game {gid} for me.", check_injury_caveat),
    ]


# ------------------------------------------------------------------ runner and summary
def run_case(client, df, system_prompt: str, case: Case, n: int) -> list:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(n):
        try:
            trace = run_once(client, df, system_prompt, case.user)
            with open(OUTPUT_DIR / f"{case.name}_run{i}.json", "w", encoding="utf-8") as f:
                json.dump(trace, f, indent=2, default=str)
            rec = {
                "ok": bool(case.check(trace)),
                "n_calls": len(trace["calls"]),
                "invalid_calls": sum(1 for c in trace["calls"] if not c["valid"]),
                "unknown_id_calls": sum(1 for c in trace["calls"] if c["known_id"] is False),
                "step_limit": trace["hit_step_limit"],
                "latency": trace["latency"],
                "error": None,
            }
        except Exception as e:
            rec = {"ok": False, "n_calls": 0, "invalid_calls": 0, "unknown_id_calls": 0,
                   "step_limit": False, "latency": None, "error": f"{type(e).__name__}: {e}"}
        records.append(rec)
        print(f"  run {i + 1}/{n}: {'ok' if rec['ok'] else ('ERR' if rec['error'] else 'FAIL')}")
    return records


def summarize(all_records: dict) -> None:
    print("\n" + "=" * 90)
    print(f"{'case':<28}{'ok':>6}{'calls':>7}{'invalid':>9}{'bad-id':>8}{'limit':>7}{'err':>5}{'lat avg/max':>14}")
    print("-" * 90)
    failing = []
    for name, recs in all_records.items():
        ok = sum(r["ok"] for r in recs) / len(recs)
        lats = [r["latency"] for r in recs if r["latency"] is not None]
        lat = f"{sum(lats) / len(lats):.1f}/{max(lats):.1f}" if lats else "-"
        print(f"{name:<28}{ok:>6.2f}{sum(r['n_calls'] for r in recs):>7}"
              f"{sum(r['invalid_calls'] for r in recs):>9}{sum(r['unknown_id_calls'] for r in recs):>8}"
              f"{sum(r['step_limit'] for r in recs):>7}{sum(1 for r in recs if r['error']):>5}{lat:>14}")
        if ok < PASS_RATE_REQUIRED:
            failing.append(name)
    print("-" * 90)
    print("invalid = calls rejected by code-side validation | bad-id = calls using an ID never supplied or returned")
    print("limit = hit MAX_STEPS without a final answer | err = request failed")
    print("\nVERDICT:", "NATIVE HOLDS" if not failing else f"FAILING: {', '.join(failing)}")
    print(f"(threshold: every case >= {PASS_RATE_REQUIRED}; inspect failing cases before deciding anything)")


if __name__ == "__main__":
    preflight_ollama()

    args = sys.argv[1:]
    baseline = "--baseline" in args
    positional = [a for a in args if not a.startswith("--")]
    n = int(positional[0]) if positional and positional[0].isdigit() else RUNS_PER_CASE
    filters = positional[1:] if positional and positional[0].isdigit() else positional

    system_prompt = BASE_PROMPT if baseline else BASE_PROMPT + INJURY_RULE
    print(f"System prompt: {'BASELINE (no injury rule)' if baseline else 'with injury rule'}")

    df = load_games_df()
    cases = [c for c in make_cases(df) if not filters or any(f in c.name for f in filters)]

    client = get_client()
    results = {}
    for case in cases:
        print(f"Running {case.name} x{n}...")
        results[case.name] = run_case(client, df, system_prompt, case, n)

    summarize(results)