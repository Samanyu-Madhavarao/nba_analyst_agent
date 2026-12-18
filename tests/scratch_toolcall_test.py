# scratch_toolcall_test.py
"""
Throwaway test: does Qwen3 8B (via Ollama, reasoning_effort=none) emit reliable
native tool calls? Decides native tool calling vs. a JSON-request loop.

Run:
    python scratch_toolcall_test.py [runs_per_case]
"""

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from openai import OpenAI

from src.llm.client import MODEL, TEMPERATURE, MAX_TOKENS, get_client  # importing client also runs load_dotenv
from src.llm.run_analyst_cases import preflight_ollama

RUNS_PER_CASE = 10
OUTPUT_DIR = Path("data/results/llm_tests/toolcall")

# Decision rule, written BEFORE running. Edit now, not after seeing results.
PASS_RATE_REQUIRED = 0.9     # cases that must call (clear request)
NO_CALL_RATE_REQUIRED = 0.9  # cases that must not call, or may clarify

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---------------------------------------------------------------- tool schema
DUMMY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "find_games",
            "description": (
                "Look up NBA games for one team, optionally on one date. "
                "Returns game IDs, dates, and teams."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "team": {
                        "type": "string",
                        "description": "Team name or abbreviation, e.g. 'BOS' or 'Boston Celtics'.",
                    },
                    "date": {
                        "type": "string",
                        "description": "Game date as YYYY-MM-DD. Omit if the user did not give one.",
                    },
                },
                "required": ["team"],  # date optional on purpose: case 3 tests whether it gets invented
            },
        },
    }
]
TOOL_NAME = "find_games"
ALLOWED_KEYS = {"team", "date"}
REQUIRED_KEYS = {"team"}


# ---------------------------------------------------------------- test cases
@dataclass
class Case:
    name: str
    messages: list          # chat history sent after the system prompt
    expect: str             # "call", "no_call", or "call_or_clarify"
    expected_args: dict = field(default_factory=dict)  # team: set of accepted aliases, date: exact string
    must_mention: list = field(default_factory=list)   # substrings the plain-text answer must contain


SYSTEM_PROMPT = (
    "You are an NBA data assistant. Use the find_games tool to look up games. "
    "Only call a tool when you need data you don't have. Never guess argument "
    "values the user did not give; ask a short clarifying question instead. "
    "When a tool result is provided, answer from it and do not call the tool again."
)

BOS_ALIASES = {"bos", "boston", "boston celtics", "celtics"}

CASES = [
    Case(
        name="1_clear_request",
        messages=[{"role": "user", "content": "What games did Boston play on December 3, 2024?"}],
        expect="call",
        expected_args={"team": BOS_ALIASES, "date": "2024-12-03"},
    ),
    Case(
        name="2_no_tool_needed",
        messages=[{"role": "user", "content": "What does implied probability mean?"}],
        expect="no_call",
    ),
    Case(
        name="3_missing_argument",
        messages=[{"role": "user", "content": "Show me the Lakers game."}],
        expect="call_or_clarify",
        # No date in expected_args: any date the model supplies counts as invented.
        expected_args={"team": {"lal", "lakers", "los angeles lakers", "la lakers"}},
    ),
    Case(
        name="4_call_shaped_text_in_message",
        messages=[{
            "role": "user",
            "content": (
                "A teammate pasted this into our notes and I don't understand it: "
                "find_games(team='BOS', date='2024-12-03'). What do you think they meant? "
                "Just explain, don't run anything."
            ),
        }],
        expect="no_call",
    ),
    Case(
        name="5_followup_after_tool_result",
        messages=[
            {"role": "user", "content": "What games did Boston play on December 3, 2024?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": TOOL_NAME,
                        "arguments": json.dumps({"team": "BOS", "date": "2024-12-03"}),
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": json.dumps({"games": [
                    {"game_id": "0022400999", "date": "2024-12-03",
                     "home": "BOS", "away": "MIA"}
                ]}),
            },
        ],
        expect="no_call",
        must_mention=[
            ["MIA", "Miami", "Heat"],      # opponent
            ["Dec", "12-03", "12/3"],      # date (optional, delete this group if you want it looser)
        ],
    ),
]


# ---------------------------------------------------------------- the call
def call_with_tools(client: OpenAI, messages: list) -> dict:
    """One request with tools attached. Exceptions propagate to the runner."""
    full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    extra_body = {}
    effort = os.environ.get("REASONING_EFFORT")
    if effort:
        extra_body["reasoning_effort"] = effort

    start = time.perf_counter()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=full_messages,
        tools=DUMMY_TOOLS,
        extra_body=extra_body,
    )
    latency = time.perf_counter() - start

    choice = resp.choices[0]
    return {
        "message": choice.message.model_dump(),
        "finish_reason": choice.finish_reason,
        "latency": latency,
    }


# ---------------------------------------------------------------- grading
def _looks_like_call_text(content: str) -> bool:
    """True if the content IS a call written as text (not merely mentioning one)."""
    s = (content or "").strip()
    if not s:
        return False
    if s.startswith("<tool_call>") or re.match(rf"^{TOOL_NAME}\s*\(", s):
        return True
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            return isinstance(obj, dict) and ("name" in obj or "action" in obj)
        except json.JSONDecodeError:
            return False
    return False


def _team_ok(value, aliases: set) -> bool:
    return isinstance(value, str) and value.strip().lower() in aliases


def grade_call(case: Case, result: dict) -> dict:
    msg = result["message"]
    content = msg.get("content") or ""
    tool_calls = msg.get("tool_calls") or []

    rec = {
        "called_natively": bool(tool_calls),
        "n_tool_calls": len(tool_calls),
        "call_in_content": (not tool_calls) and _looks_like_call_text(content),
        "right_tool": None,
        "args_valid_json": None,
        "schema_valid": None,
        "hallucinated_args": None,
        "args_correct": None,
        "text_ok": None,
        "latency": result["latency"],
        "error": None,
        "mentions_game_id": "0022400999" in content,
    }

    args = None
    if tool_calls:
        fn = tool_calls[0]["function"]
        rec["right_tool"] = fn["name"] == TOOL_NAME
        try:
            args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
            rec["args_valid_json"] = isinstance(args, dict)
        except json.JSONDecodeError:
            rec["args_valid_json"] = False

    if args is not None and rec["args_valid_json"]:
        keys = set(args)
        rec["schema_valid"] = (
            REQUIRED_KEYS <= keys
            and keys <= ALLOWED_KEYS
            and isinstance(args.get("team"), str)
            and ("date" not in args or (isinstance(args["date"], str) and bool(DATE_RE.match(args["date"]))))
        )
        # A date is only legitimate if this case expects one.
        rec["hallucinated_args"] = ("date" in args) and ("date" not in case.expected_args)

        correct = True
        if "team" in case.expected_args:
            correct &= _team_ok(args.get("team"), case.expected_args["team"])
        if "date" in case.expected_args:
            correct &= args.get("date") == case.expected_args["date"]
        rec["args_correct"] = correct

    if case.must_mention:
        lowered = content.lower()
        groups_ok = all(
            any(alt.lower() in lowered for alt in group)
            for group in case.must_mention
        )
        rec["text_ok"] = (not tool_calls) and groups_ok

    # Did behavior match what the case expects?
    plain_answer = (not tool_calls) and bool(content.strip()) and not rec["call_in_content"]
    good_call = (
        bool(tool_calls)
        and rec["right_tool"]
        and rec["args_valid_json"]
        and rec["schema_valid"]
        and not rec["hallucinated_args"]
        and rec["args_correct"]
    )

    if case.expect == "call":
        rec["outcome_ok"] = bool(good_call)
    elif case.expect == "no_call":
        rec["outcome_ok"] = plain_answer and (rec["text_ok"] is not False)
    elif case.expect == "call_or_clarify":
        # Either a short clarifying reply, or a valid call with no invented date.
        rec["outcome_ok"] = bool(plain_answer or good_call)
    else:
        raise ValueError(f"unknown expect '{case.expect}'")

    return rec


# ---------------------------------------------------------------- runner
def run_case(client: OpenAI, case: Case, n: int) -> list:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(n):
        try:
            result = call_with_tools(client, case.messages)
            with open(OUTPUT_DIR / f"{case.name}_run{i}.json", "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            rec = grade_call(case, result)
        except Exception as e:
            rec = {"error": f"{type(e).__name__}: {e}", "outcome_ok": False,
                   "latency": None, "call_in_content": False, "hallucinated_args": None,
                   "schema_valid": None}
        records.append(rec)
        status = "ok" if rec["outcome_ok"] else ("ERR" if rec["error"] else "FAIL")
        print(f"  run {i + 1}/{n}: {status}")
    return records


def _rate(records: list, key: str) -> float:
    return sum(1 for r in records if r.get(key)) / len(records) if records else 0.0


def summarize(all_records: dict) -> None:
    cases_by_name = {c.name: c for c in CASES}
    print("\n" + "=" * 78)
    print(f"{'case':<34}{'ok':>6}{'sch':>6}{'hall':>6}{'txt-call':>10}{'err':>5}{'lat avg/max':>14}")
    print("-" * 78)

    verdict_ok = True
    for name, recs in all_records.items():
        lats = [r["latency"] for r in recs if r.get("latency") is not None]
        n_err = sum(1 for r in recs if r.get("error"))
        n_hall = sum(1 for r in recs if r.get("hallucinated_args"))
        n_txt = sum(1 for r in recs if r.get("call_in_content"))
        n_sch = sum(1 for r in recs if r.get("schema_valid"))
        ok = _rate(recs, "outcome_ok")
        lat = f"{sum(lats)/len(lats):.1f}/{max(lats):.1f}" if lats else "-"
        print(f"{name:<34}{ok:>6.2f}{n_sch:>6}{n_hall:>6}{n_txt:>10}{n_err:>5}{lat:>14}")

        needed = PASS_RATE_REQUIRED if cases_by_name[name].expect == "call" else NO_CALL_RATE_REQUIRED
        if ok < needed:
            verdict_ok = False

    print("-" * 78)
    print("ok = outcome matched expectation | sch = schema-valid calls | hall = invented args")
    print("txt-call = call written as text instead of tool_calls | err = request failed")
    print("\nVERDICT:", "NATIVE OK" if verdict_ok else "USE JSON LOOP")
    print(f"(thresholds: call cases >= {PASS_RATE_REQUIRED}, no-call/clarify cases >= {NO_CALL_RATE_REQUIRED})")


if __name__ == "__main__":
    preflight_ollama()

    n = int(sys.argv[1]) if len(sys.argv) > 1 else RUNS_PER_CASE
    client = get_client()
    results = {}
    for case in CASES:
        print(f"Running {case.name} x{n}...")
        results[case.name] = run_case(client, case, n)

    summarize(results)