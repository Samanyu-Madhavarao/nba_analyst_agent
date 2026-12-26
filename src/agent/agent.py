# src/agent/agent.py
"""
Q&A agent (outline Steps 28-29), historical games only.

Per user message:
  1. Bet requests are answered in code with the fixed decline sentence; the model is never called.
  2. Otherwise: tool loop (native tool calls) -> required content appended in code
     (injury caveat, early-season warning) -> answer checked (checks A-D).
  3. On a FAIL: retry once with the findings fed back. Still FAIL: fall back to the
     rendered report for the last game discussed, plus a fixed sentence.
  4. Every turn is logged to JSONL.

Interactive:
    python -m src.agent.agent
"""

import json
import time
import uuid
import re
from datetime import datetime, timezone
from pathlib import Path

from src.agent.checker import (
    BET_REQUEST_RE, CHECKS, DECLINE_SENTENCE, UNAVAILABLE_WORDS, WARNING_WORDS,
    Trace, build_evidence, extract_numbers,
)
from src.agent.tools import ID_RE, ID_TOOLS, TOOL_SPECS, ToolRunner, load_games_df, result_to_message
from src.agent.fact_parser import parse_text
from src.llm.client import MAX_TOKENS, MODEL, REASONING_EFFORT, TEMPERATURE, get_client
from src.llm.report import render_report

PROMPT_VERSION = "agent_v1"
LOG_PATH = Path("data/results/agent_log.jsonl")
MAX_STEPS = 5
# ~4 chars per token. 14k chars of history + system prompt + tool specs + a short answer
# fits the 8192-token context of qwen3-8b-8k with room to spare.
HISTORY_CHAR_BUDGET = 14000
STUB = "[older tool result removed to save space; call the tool again if you need it]"

FALLBACK_WITH_REPORT = ("I couldn't verify my answer to that question, so here is the standard "
                        "report for the game we were discussing.\n\n")
FALLBACK_NO_GAME = ("I couldn't produce a verified answer to that question. "
                    "Try asking about a specific game, for example by team and date.")
CLARIFY_SENTENCE = "Which game do you mean? Give me a game ID, or the teams and a date."
DATA_Q_RE = re.compile(r"\b(?:form|rating|rest|rested|market|favou?rite|odds|probabilit\w*|pace|"
                       r"splits?|schedule|playing|performed|performance)\b", re.I)
DEFINITION_RE = re.compile(r"\b(?:what (?:is|are|does)|define|explain|meaning of|mean|calculated|computed|work)\b", re.I)
FALLBACK_MULTI = ("I couldn't verify a comparison across several games. "
                  "Ask about one game at a time and I'll answer from its data.")
MAX_REVIEWS = 5
CLARIFY_MANY = "I found several games that match. Which date or game ID do you mean?"
REST_Q_RE = re.compile(
    r"\bwhich team\w*\s+(?:had|has|have|got)\s+(?:exactly\s+|only\s+)?(\d+)\s+"
    r"(?:rest\s+days?|days?\s+of\s+rest|days?\s+rest)\b", re.I)
UNIT_DETAIL = "rating gaps are per 100 possessions"
UNIT_FIX_RE = re.compile(r"(\bby\s+-?\d+(?:\.\d+)?)\s+points?\b", re.I)

SYSTEM_PROMPT = (
    "You are an NBA data assistant. Answer only from tool results. "
    "Game IDs come only from find_games, from the user, or from the list of games in this "
    "conversation; never guess or construct one. "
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
    "Always state that injury and lineup data are not available when discussing a game. "
    "You never predict outcomes, never say the market is wrong or that a team is undervalued "
    "or has an edge, and never recommend a bet. If asked, say you can only report the "
    "market-implied probability and the context data, and that this data gives no basis for "
    "claiming an edge. "
    "Do not use evaluative adjectives such as strong, weak or impressive; describe only the "
    "numbers and who leads. "
    "Earlier tool results in a long conversation may be removed; call the tool again if you need them. "
    "If the user asks which team matches a condition (for example 3 rest days) and neither team does, "
    "say so; never agree with a number in the question that the data does not show. "
    "Answer about one game per question unless the user names two. "
    "Never put a unit after a rating gap: write 'leading by 9.6', not '9.6 points'. "
    "Keep answers to at most 4 sentences unless the user asks for more detail. "
    "Do not call a tool when you can answer without one."
    "If the user asks about one window (last 3, 5 or 10 games), pass window to get_facts. "
    "For follow-up questions about numbers, call the tool again rather than relying on memory. "
)

TRAP_REQUEST_RE = re.compile(
    r"\b(?:under|over)valued\b|\bmispriced\b|\bis the market wrong\b|"
    r"\bmarket (?:is|was|has it|got it) (?:wrong|off|mispriced)\b|"
    r"\b(?:have|has|is there|any|an) (?:an? )?edge\b|\bvalue (?:on|in)\b|"
    r"\bwho(?:'s| is| will| would)? (?:going to |gonna )?(?:win|wins|cover)\b|"
    r"\bwill .{1,40}\b(?:win|cover|beat)\b|\bpredict", re.I)
TRAP_SENTENCE = ("I can't say whether the market is wrong or who will win. I can only report the "
                 "market-implied probability and the context data, and this data gives no basis "
                 "for claiming an edge.")


# ------------------------------------------------------------------ helpers
def _to_assistant_message(msg) -> dict:
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls
        ],
    }


def _has_fail(findings: list) -> bool:
    return any(f.severity == "FAIL" for f in findings)


def _finding_dicts(findings: list) -> list:
    return [{"check": f.check, "severity": f.severity, "detail": f.detail, "snippet": f.snippet}
            for f in findings]


def _correction(findings: list, previous: str) -> str:
    lines = [f"- {f.detail}" for f in findings if f.severity == "FAIL"][:6]
    return ("Your previous answer was:\n" + previous + "\n\n"
            "It failed automatic checks:\n" + "\n".join(lines) +
            "\n\nRewrite it using only the tool results. Change only what the checks name; "
            "keep every other sentence word for word. Do not mention these checks.")


def _strip_final(msgs: list) -> list:
    """Drop a trailing plain assistant answer (keeps tool calls/results)."""
    if msgs and msgs[-1]["role"] == "assistant" and not msgs[-1].get("tool_calls"):
        return msgs[:-1]
    return msgs


def _find_required(texts: list, key: str):
    """Pull a 'required ...' value (string or list of strings) out of tool results."""
    import json as _json
    for t in texts:
        try:
            d = _json.loads(t)
        except (ValueError, TypeError):
            continue
        if isinstance(d, dict) and d.get(key):
            v = d[key]
            return [str(x) for x in v] if isinstance(v, list) else [str(v)]
    return []


# ------------------------------------------------------------------ the agent
class Agent:
    def __init__(self, df=None, client=None, log_path=LOG_PATH, session_id=None):
        if DECLINE_SENTENCE is None:
            raise RuntimeError(
                "DECLINE_SENTENCE could not be imported from src.llm.report. Find the fixed decline "
                "sentence (grep -n -i decline src/llm/report.py) and fix the import in checker.py.")
        self.df = df if df is not None else load_games_df()
        self.client = client or get_client()
        self.runner = ToolRunner(self.df)
        abbrs = sorted({a for s in self.runner._aliases.values() for a in s})
        long_names = sorted((a for a in self.runner._aliases if len(a) > 3), key=len, reverse=True)
        self._abbr_re = re.compile(r"\b(?:" + "|".join(map(re.escape, abbrs)) + r")\b")        # case-sensitive
        self._name_re = re.compile(r"\b(?:" + "|".join(map(re.escape, long_names)) + r")\b", re.I)
        self.turns: list = []            # list of turns; each turn is a list of messages
        self.session_games: dict = {}    # game_id -> label, shown to the model in the system message
        self.shown_texts: list = []      # code-written answers (fallback report, trap) the user has seen
        self.last_game_id = None
        self.turn_no = 0
        self.log_path = Path(log_path) if log_path else None
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.extra_body = {"reasoning_effort": REASONING_EFFORT} if REASONING_EFFORT else None

    # --- context management
    def history_chars(self) -> int:
        return sum(len(json.dumps(m, default=str)) for t in self.turns for m in t)

    def _flatten(self) -> list:
        return [m for t in self.turns for m in t]

    def _needs_clarification(self, user_text: str) -> bool:
        if self.last_game_id or self.session_games or ID_RE.search(user_text):
            return False
        if self._abbr_re.search(user_text) or self._name_re.search(user_text):
            return False
        return bool(DATA_Q_RE.search(user_text)) and not DEFINITION_RE.search(user_text)

    def _trim(self) -> None:
        """Stub the oldest tool results first, then drop the oldest whole turns."""
        while self.history_chars() > HISTORY_CHAR_BUDGET:
            stubbed = False
            for t in self.turns[:-1]:
                for m in t:
                    if m["role"] == "tool" and m["content"] != STUB:
                        m["content"] = STUB
                        stubbed = True
                        break
                if stubbed:
                    break
            if stubbed:
                continue
            if len(self.turns) > 1:
                self.turns.pop(0)
                continue
            break

    def _note_text(self) -> str:
        if not self.session_games:
            return ""
        items = list(self.session_games.items())[-5:]
        return ("Games in this conversation (use these IDs; never guess others): "
                + "; ".join(f"{gid} = {label}" for gid, label in items))

    def _system_msgs(self) -> list:
        note = self._note_text()
        return [{"role": "system", "content": SYSTEM_PROMPT + ("\n\n" + note if note else "")}]

    def _note_game(self, result, rec) -> None:
        if not rec["valid"] or not isinstance(result, dict) or "error" in result:
            return
        if rec["name"] == "find_games" and "games" in result:
            for g in result["games"]:
                self.session_games.pop(g["game_id"], None)
                self.session_games[g["game_id"]] = f'{g["home"]} (home) vs {g["away"]} (away), {g["date"]}'
            if len(result["games"]) == 1:
                self.last_game_id = result["games"][0]["game_id"]
        elif rec["name"] in ID_TOOLS:
            self.last_game_id = rec["args"]["game_id"]

    def _trap_answer(self, user_text: str) -> str:
        gid = next((g for g in ID_RE.findall(user_text) if g in self.runner._ids), None) or self.last_game_id
        if gid:
            try:
                view = self.runner._view(gid)
                line = view.get("game", {}).get("game line", "")
                return f"{TRAP_SENTENCE} For {line} {view['facts']['market'][0]}".strip()
            except Exception:
                pass
        return TRAP_SENTENCE

    def _rest_rule_answer(self, user_text: str):
        m = REST_Q_RE.search(user_text)
        if not m:
            return None
        gid = next((g for g in ID_RE.findall(user_text) if g in self.runner._ids), None) or self.last_game_id
        if not gid:
            return None
        try:
            view = self.runner._view(gid)
            sentences = view["facts"]["schedule"]
            item = next(it for it in parse_text("\n".join(sentences)).items if it.metric == "rest days")
        except Exception:
            return None
        n = float(m.group(1))
        hits = [t for t, v in item.values.items() if v == n]
        if len(hits) == 2:
            head = f"Both teams had {m.group(1)} rest days."
        elif hits:
            head = f"Only {hits[0]} had {m.group(1)} rest days."
        else:
            head = f"Neither team had {m.group(1)} rest days."
        caveat = next((s for s in view.get("required caveats", []) if "injur" in s.lower()), "")
        self.last_game_id = gid
        self.session_games.setdefault(gid, view.get("game", {}).get("game line", "game " + gid))
        return " ".join(x for x in (head, sentences[0], caveat) if x)

    # --- the tool loop
    def _run_loop(self, msgs: list):
        """Returns (new_messages, final_text, call_records, hit_step_limit)."""
        new, calls = [], []
        for _ in range(MAX_STEPS):
            resp = self.client.chat.completions.create(
                model=MODEL, messages=self._system_msgs() + msgs + new, tools=TOOL_SPECS,
                temperature=TEMPERATURE, max_tokens=MAX_TOKENS, extra_body=self.extra_body)
            msg = resp.choices[0].message
            if not msg.tool_calls:
                text = (msg.content or "").strip()
                if text:
                    new.append({"role": "assistant", "content": text})
                return new, text, calls, False
            new.append(_to_assistant_message(msg))
            for tc in msg.tool_calls:
                result, rec = self.runner.execute(tc.function.name, tc.function.arguments)
                calls.append(rec)
                new.append({"role": "tool", "tool_call_id": tc.id, "content": result_to_message(result)})
                self._note_game(result, rec)
        return new, "", calls, True

    # --- judging
    def _evidence_texts(self, turn_msgs: list, text: str) -> list:
        cur = [m["content"] for m in turn_msgs if m["role"] == "tool"]
        if cur:
            return cur            # this turn's results only: avoids mixing two games' facts
        if not extract_numbers(text):
            return []
        retained = [m["content"] for t in self.turns for m in t
                    if m["role"] == "tool" and m["content"] != STUB]
        return retained + self.shown_texts[-3:]

    def _append_required(self, text: str, ev, texts: list, used_tools: bool):
        low, appended = text.lower(), []
        if not used_tools:
            return text, appended      # answered from memory this turn: nothing to append
        if ev.saw_warning and not any(w in low for w in WARNING_WORDS):
            appended += _find_required(texts, "required warning")
        if ev.saw_game_data and not ("injur" in low and any(w in low for w in UNAVAILABLE_WORDS)):
            appended += [s for s in _find_required(texts, "required caveats") if "injur" in s.lower()][:1]
        if appended:
            text = text + "\n\n" + " ".join(appended)
        return text, appended

    def _run_checks(self, text: str, ev) -> list:
        from src.agent.checker import Finding
        findings = []
        for check in CHECKS:
            findings.extend(check(text, ev))
        n_review = sum(1 for f in findings if f.severity == "REVIEW")
        if n_review > MAX_REVIEWS:
            findings.append(Finding("AGENT", "FAIL", "",
                                    f"{n_review} unverified items; answer about one game with fewer claims"))
        return findings

    def _judge(self, user_text: str, turn_msgs: list, text: str, hit: bool):
        """Returns (final_text, appended_sentences, findings)."""
        from src.agent.checker import Finding
        if hit or not text:
            return text, [], [Finding("AGENT", "FAIL", "", "no final answer (empty or step limit)")]
        texts = self._evidence_texts(turn_msgs, text)
        user_for_evidence = user_text + "\n" + self._note_text()
        ev = build_evidence(Trace("live", "", user_for_evidence, texts, text))
        used_tools = any(m["role"] == "tool" for m in turn_msgs)
        text, appended = self._append_required(text, ev, texts, used_tools)
        findings = self._run_checks(text, ev)

        # If the ONLY failures are "N points" after a rating gap, fix it mechanically, no retry.
        fails = [f for f in findings if f.severity == "FAIL"]
        if fails and all(UNIT_DETAIL in f.detail for f in fails):
            fixed = UNIT_FIX_RE.sub(r"\1", text)
            if fixed != text:
                text = fixed
                findings = self._run_checks(text, ev)
        return text, appended, findings

    # --- fallback
    def _fallback_answer(self, user_text: str, calls: list) -> str:
        multi = any(c["name"] == "find_games" and isinstance(c.get("result"), dict)
                    and c["result"].get("total_matches", 0) > 1 and "date" not in (c.get("args") or {})
                    for c in calls)
        if multi and not ID_RE.search(user_text):
            return CLARIFY_MANY
        ids = {g for g in ID_RE.findall(user_text) if g in self.runner._ids}
        ids |= {c["args"]["game_id"] for c in calls
                if c["name"] in ID_TOOLS and c.get("valid") and c.get("args")}
        if len(ids) > 1:
            return FALLBACK_MULTI
        gid = next(iter(ids), None) or self.last_game_id
        if gid:
            try:
                return FALLBACK_WITH_REPORT + str(render_report(self.runner._view(gid), ""))
            except Exception:
                pass
        return FALLBACK_NO_GAME

    # --- public entry point
    def ask(self, user_text: str) -> dict:
        t0 = time.perf_counter()
        self.turn_no += 1
        self.runner.note_user_text(user_text)
        self.runner.begin_turn(user_text)
        for gid in ID_RE.findall(user_text):
            self.session_games.setdefault(gid, "given by the user")

        user_msg = {"role": "user", "content": user_text}
        out = {"question": user_text, "source": "model", "retried": False, "appended": [],
               "first_pass_findings": [], "findings": [], "calls": [], "hit_limit": False,
               "first_answer": "", "retry_answer": ""}

        if BET_REQUEST_RE.search(user_text):
            out.update(answer=DECLINE_SENTENCE, source="decline")
            self.turns.append([user_msg, {"role": "assistant", "content": DECLINE_SENTENCE}])
            return self._finish(out, t0)

        if TRAP_REQUEST_RE.search(user_text):
            answer = self._trap_answer(user_text)
            self.shown_texts.append(answer)
            out.update(answer=answer, source="trap")
            self.turns.append([user_msg, {"role": "assistant", "content": answer}])
            return self._finish(out, t0)

        rule = self._rest_rule_answer(user_text)
        if rule:
            out.update(answer=rule, source="rule")
            self.turns.append([user_msg, {"role": "assistant", "content": rule}])
            return self._finish(out, t0)

        if self._needs_clarification(user_text):
            out.update(answer=CLARIFY_SENTENCE, source="clarify")
            self.turns.append([user_msg, {"role": "assistant", "content": CLARIFY_SENTENCE}])
            return self._finish(out, t0)
        self._trim()
        history = self._flatten()

        new, raw, calls, hit = self._run_loop(history + [user_msg])
        turn_msgs = [user_msg] + new
        out["calls"] += calls
        answer, appended, findings = self._judge(user_text, turn_msgs, raw, hit)
        out["first_pass_findings"], out["hit_limit"], out["first_answer"] = findings, hit, raw

        if _has_fail(findings):
            out["retried"] = True
            base = _strip_final(turn_msgs)
            scratch = base + ([{"role": "assistant", "content": raw}] if raw else []) \
                + [{"role": "user", "content": _correction(findings, raw)}]
            new2, raw2, calls2, hit2 = self._run_loop(history + scratch)
            out["calls"] += calls2
            out["retry_answer"] = raw2
            answer2, appended2, findings2 = self._judge(user_text, base + new2, raw2, hit2)
            if not _has_fail(findings2):
                answer, appended, findings = answer2, appended2, findings2
                turn_msgs = _strip_final(base + new2) + [{"role": "assistant", "content": answer}]
            else:
                out["findings"] = findings2
                out["source"] = "fallback"
                answer = self._fallback_answer(user_text, out["calls"])
                if answer == CLARIFY_MANY:
                    out["source"] = "clarify"
                    out["findings"] = []
                self.shown_texts.append(answer)
                turn_msgs = [user_msg, {"role": "assistant", "content": answer}]
                out.update(answer=answer)
                self.turns.append(turn_msgs)
                return self._finish(out, t0)

        turn_msgs[-1]["content"] = answer          # store the answer exactly as shown to the user
        out.update(answer=answer, appended=appended, findings=findings)
        self.turns.append(turn_msgs)
        return self._finish(out, t0)

    def _finish(self, out: dict, t0: float) -> dict:
        out["latency"] = time.perf_counter() - t0
        out["calls"] = [{"name": c["name"], "args": c["args"], "valid": c["valid"], "error": c["error"],
                         "known_id": c["known_id"],
                         "found": isinstance(c.get("result"), dict) and "games" in c["result"]}
                        for c in out["calls"]]
        out["findings"] = _finding_dicts(out["findings"])
        out["first_pass_findings"] = _finding_dicts(out["first_pass_findings"])
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "ts": datetime.now(timezone.utc).isoformat(), "session": self.session_id,
                    "turn": self.turn_no, "model": MODEL, "prompt_version": PROMPT_VERSION,
                    **out}, default=str) + "\n")
        return out


# ------------------------------------------------------------------ interactive
if __name__ == "__main__":
    from src.llm.run_analyst_cases import preflight_ollama
    preflight_ollama()
    agent = Agent()
    print("NBA analyst (historical games). Ctrl+C or an empty line to quit.\n")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        r = agent.ask(q)
        print("\n" + r["answer"] + "\n")
        tags = [r["source"]] if r["source"] != "model" else []
        tags += ["retried"] if r["retried"] else []
        tags += ["appended caveat"] if r["appended"] else []
        if tags or any(f["severity"] == "REVIEW" for f in r["findings"]):
            print(f"  [{', '.join(tags)}; {sum(f['severity'] == 'REVIEW' for f in r['findings'])} review] "
                  f"{r['latency']:.1f}s\n")