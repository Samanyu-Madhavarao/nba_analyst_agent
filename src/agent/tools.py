# src/agent/tools.py
"""
Agent tools (outline Step 28), historical games only.

Each tool returns a slice of the existing facts view (predict_game ->
build_llm_view -> render_report). There is no second path to the data.
Validation, ID discipline and error handling all live here in code, so the
model never decides them.

Usage in the agent loop:
    runner = ToolRunner(load_games_df())
    runner.note_user_text(user_message)           # IDs the user typed count as known
    result, rec = runner.execute(name, raw_args)  # result goes back to the model

Self-check (run once after editing):
    python -m src.agent.tools
"""

import json
import re
from datetime import datetime

import pandas as pd

from src.llm.facts import build_llm_view
from src.llm.report import render_report
from src.prediction.logistic_regression import FEATURE_PATH
from src.prediction.predict import predict_game

ID_RE = re.compile(r"\b\d{10}\b")
GAME_ID_RE = re.compile(r"^\d{10}$")
MAX_RESULTS = 5  # find_games rows returned; keeps tool output small for the 8k context

# ------------------------------------------------------------------ sections
SECTION_DESCRIPTIONS = {
    "market": "market-implied win probabilities and moneyline odds",
    "form": "recent team performance: last 3/5/10 game net, offensive, and defensive rating and pace",
    "splits": "home and road performance: home team's home net rating and away team's road net rating",
    "schedule": "rest days and back-to-backs for each team, and recent game load",
}
SECTIONS = list(SECTION_DESCRIPTIONS)
SECTIONS_TEXT = "; ".join(f"{k}: {v}" for k, v in SECTION_DESCRIPTIONS.items())

# Top-level keys of the facts view that must travel with every get_facts result,
# so a warning or caveat can't be dropped by slicing. Attached only when present
# ("required warning" exists for early-season games only).
ALWAYS_INCLUDE = ["required warning", "required context", "required caveats"]

# ------------------------------------------------------------------ tool specs
TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "find_games",
        "description": (
            "Look up NBA games for one team, optionally on one date and/or against one opponent. "
            "Returns game IDs, dates, and teams (most recent first). "
            "This is the only way to get a game_id."
        ),
        "parameters": {"type": "object", "properties": {
            "team": {"type": "string", "description": "Team name or abbreviation, e.g. 'BOS' or 'Boston Celtics'."},
            "date": {"type": "string", "description": "YYYY-MM-DD. Omit if the user gave no date."},
            "opponent": {"type": "string", "description": "Opposing team. Omit unless the user named one."},
        }, "required": ["team"]},
    }},
    {"type": "function", "function": {
        "name": "get_facts",
        "description": (f"Get one section of the facts for a game, by game_id. Sections: {SECTIONS_TEXT}. "
                        "For the form section you may pass window to get only one last-N-games window."),
        "parameters": {"type": "object", "properties": {
            "game_id": {"type": "string", "description": "A game_id returned by find_games or given by the user."},
            "section": {"type": "string", "enum": SECTIONS, "description": f"Which section to fetch. {SECTIONS_TEXT}."},
            "window": {"type": "string", "enum": ["3", "5", "10"],
                       "description": "Optional, form section only: return just the last N games window."},
        }, "required": ["game_id", "section"]},
    }},
    {"type": "function", "function": {
        "name": "get_report",
        "description": "Get the full pre-game report for a game, by game_id.",
        "parameters": {"type": "object", "properties": {
            "game_id": {"type": "string", "description": "A game_id returned by find_games or given by the user."},
        }, "required": ["game_id"]},
    }},
]

# Validation is derived from the specs above so there is one source of truth.
def _schema_of(spec: dict) -> dict:
    params = spec["function"]["parameters"]
    return {
        "required": set(params.get("required", [])),
        "allowed": set(params["properties"]),
        "enums": {k: v["enum"] for k, v in params["properties"].items() if "enum" in v},
    }


SCHEMAS = {s["function"]["name"]: _schema_of(s) for s in TOOL_SPECS}
ID_TOOLS = {"get_facts", "get_report"}

# "Los Angeles" / "LA" can't be resolved to one team; force the ambiguity.
FORCED_AMBIGUOUS = {"los angeles": {"LAL", "LAC"}, "la": {"LAL", "LAC"}, "l.a.": {"LAL", "LAC"}}


# ------------------------------------------------------------------ data
def load_games_df() -> pd.DataFrame:
    df = pd.read_parquet(FEATURE_PATH)
    df["GAME_ID"] = df["GAME_ID"].astype(str)
    return df


def result_to_message(result: dict) -> str:
    """Serialize a tool result for the 'tool' role message."""
    return json.dumps(result, default=str)


def _build_aliases(df: pd.DataFrame) -> dict:
    """alias (lowercase) -> set of team abbreviations, derived from the data itself."""
    pairs = set()
    for side in ("home", "away"):
        pairs |= set(zip(df[f"{side}_TEAM_ABBREVIATION"], df[f"{side}_TEAM_NAME"]))

    aliases: dict = {}

    def add(alias: str, abbr: str) -> None:
        alias = alias.strip().lower()
        if alias:
            aliases.setdefault(alias, set()).add(abbr)

    for abbr, name in pairs:
        words = name.split()
        add(abbr, abbr)
        add(name, abbr)
        add(words[-1], abbr)                      # nickname: "Celtics"
        if len(words) > 1:
            add(" ".join(words[:-1]), abbr)       # city: "Boston"
        if len(words) > 2:
            add(" ".join(words[-2:]), abbr)       # "Trail Blazers"
            add(" ".join(words[:-2]), abbr)       # "Portland"

    for alias, abbrs in FORCED_AMBIGUOUS.items():
        aliases[alias] = set(abbrs)
    return aliases


# ------------------------------------------------------------------ runner
class ToolRunner:
    def __init__(self, df: pd.DataFrame, enforce_known_ids: bool = True):
        self.df = df
        self.enforce_known_ids = enforce_known_ids
        self.known_ids: set = set()   # IDs the user typed or find_games returned, this session
        self._ids = set(df["GAME_ID"])
        self._dates = pd.to_datetime(df["GAME_DATE"]).dt.normalize()
        self._aliases = _build_aliases(df)
        self.turn_cap = 1
        self.turn_games: set = set()

    def begin_turn(self, user_text: str) -> None:
        """Reset the per-question game cap. Two games only when the user named two IDs or asked to compare."""
        n_ids = len(set(ID_RE.findall(user_text)))
        compare = bool(re.search(r"\b(?:compare|versus|vs\.?|both|each of)\b", user_text, re.I))
        self.turn_cap = max(1, n_ids, 2 if compare else 1)
        self.turn_games = set()

    # --- session state
    def note_user_text(self, text: str) -> None:
        """Call on every user message: IDs the user typed count as known."""
        self.known_ids.update(ID_RE.findall(text))

    # --- entry point
    def execute(self, name: str, raw_args) -> tuple:
        """Validate in code, then run. Returns (result_for_model, call_record)."""
        rec = {"name": name, "raw_args": raw_args, "args": None, "valid": False,
               "error": None, "known_id": None}

        error = self._validate(name, raw_args, rec)
        if error is None and name in ID_TOOLS:
            error = self._check_game_id(rec["args"]["game_id"], rec)
        if error is None and name in ID_TOOLS:
            gid = rec["args"]["game_id"]
            if gid not in self.turn_games and len(self.turn_games) >= self.turn_cap:
                error = ("only one game can be discussed per question. Answer about the game already "
                         "fetched, or ask the user which game they mean.")
            else:
                self.turn_games.add(gid)
        if error:
            rec["error"] = error
            rec["result"] = {"error": error}
            return rec["result"], rec

        rec["valid"] = True
        try:
            result = getattr(self, f"_tool_{name}")(rec["args"])
        except Exception as e:  # tool bugs and data problems become a result the model must report
            result = {"error": f"{name} failed: {type(e).__name__}: {e}"}
            rec["error"] = result["error"]
        rec["result"] = result
        return result, rec

    # --- validation
    def _validate(self, name: str, raw_args, rec: dict):
        if name not in SCHEMAS:
            return f"unknown tool '{name}'"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            return "arguments are not valid JSON"
        if not isinstance(args, dict):
            return "arguments must be a JSON object"
        rec["args"] = args
        if isinstance(args.get("window"), int) and not isinstance(args.get("window"), bool):
            args["window"] = str(args["window"])    # models often send 5 instead of "5"

        schema, keys = SCHEMAS[name], set(args)
        if not schema["required"] <= keys:
            return f"missing required: {sorted(schema['required'] - keys)}"
        if not keys <= schema["allowed"]:
            return f"unexpected arguments: {sorted(keys - schema['allowed'])}"
        if any(not isinstance(v, str) or not v.strip() for v in args.values()):
            return "all arguments must be non-empty strings"
        for key, allowed in schema["enums"].items():
            if key in args and args[key] not in allowed:
                return f"invalid {key} '{args[key]}'; valid: {allowed}"
        if "date" in args:
            try:
                datetime.strptime(args["date"], "%Y-%m-%d")
            except ValueError:
                return "date must be a real date in YYYY-MM-DD format"
        return None

    def _check_game_id(self, game_id: str, rec: dict):
        if not GAME_ID_RE.match(game_id):
            return "game_id must be a 10-digit string such as '0022400999'"
        rec["known_id"] = game_id in self.known_ids
        if self.enforce_known_ids and not rec["known_id"]:
            return ("game_id was not given by the user or returned by find_games; "
                    "call find_games to get a valid game_id")
        if game_id not in self._ids:
            return f"unknown game_id '{game_id}'"
        return None

    # --- team resolution
    def _resolve_team(self, text: str) -> tuple:
        abbrs = self._aliases.get(text.strip().lower())
        if not abbrs:
            return None, f"unknown team '{text}'"
        if len(abbrs) > 1:
            return None, f"ambiguous team '{text}': could be {sorted(abbrs)}; ask the user which one"
        return next(iter(abbrs)), None

    # --- tools
    def _tool_find_games(self, args: dict) -> dict:
        team, err = self._resolve_team(args["team"])
        if err:
            return {"error": err}
        df = self.df
        home, away = df["home_TEAM_ABBREVIATION"], df["away_TEAM_ABBREVIATION"]

        if "opponent" in args:
            opp, err = self._resolve_team(args["opponent"])
            if err:
                return {"error": err}
            mask = ((home == team) & (away == opp)) | ((home == opp) & (away == team))
        else:
            mask = (home == team) | (away == team)

        if "date" in args:
            mask &= self._dates == pd.Timestamp(args["date"])

        hits = df[mask].assign(_d=self._dates[mask]).sort_values("_d", ascending=False)
        if hits.empty:
            return {"error": (
                f"no game found in the data for {args['team']}"
                + (f" vs {args['opponent']}" if "opponent" in args else "")
                + (f" on {args['date']}" if "date" in args else "")
                + f"; the data covers {self._dates.min().date()} to {self._dates.max().date()} "
                  f"and not every season"
            )}

        shown = hits.head(MAX_RESULTS)
        games = [{"game_id": r["GAME_ID"], "date": str(r["_d"].date()),
                  "home": r["home_TEAM_ABBREVIATION"], "away": r["away_TEAM_ABBREVIATION"]}
                 for _, r in shown.iterrows()]
        self.known_ids.update(g["game_id"] for g in games)

        out = {"games": games, "total_matches": len(hits)}
        notes = []
        if len(hits) > len(games):
            notes.append(f"showing the {len(games)} most recent of {len(hits)}; pass a date or opponent to narrow.")
        if len(hits) > 1 and "date" not in args:
            notes.append("Several games match and the user gave no date. Ask which one, or answer only "
                         "about the most recent game. Do not summarize all of them.")
        if notes:
            out["note"] = " ".join(notes)
        return out

    def _view(self, game_id: str) -> dict:
        return build_llm_view(predict_game(game_id, self.df))

    def _tool_get_report(self, args: dict) -> dict:
        view = self._view(args["game_id"])
        return {"game_id": args["game_id"], "report": render_report(view, "")}

    def _tool_get_facts(self, args: dict) -> dict:
        view = self._view(args["game_id"])
        section = args["section"]
        if section not in view["facts"]:
            return {"error": f"section '{section}' is not available for game {args['game_id']}"}

        facts = view["facts"][section]
        window = args.get("window")
        if window:
            if section != "form":
                return {"error": "window only applies to the form section"}
            facts = [s for s in facts if s.startswith(f"Last {window} ")]
            if not facts:
                return {"error": f"no form facts for the last {window} games in game {args['game_id']}"}

        out = {
            "game_id": args["game_id"],
            "game": view["game"],
            "section": section,
            "facts": facts,
        }
        if window:
            out["window"] = window
        for k in ALWAYS_INCLUDE:
            if k in view:
                out[k] = view[k]
        return out


# ------------------------------------------------------------------ self-check
if __name__ == "__main__":
    df = load_games_df()
    runner = ToolRunner(df)

    # Validation: a null date must be rejected
    _, rec = runner.execute("find_games", {"team": "Boston", "date": None})
    assert not rec["valid"], "null date should be rejected"

    # Pick a mid-season game with full 10-game windows, not the newest game
    full = df[(df["home_last_10_games_available"] == 10) & (df["away_last_10_games_available"] == 10)]
    sample = full.sample(1, random_state=0).iloc[0]
    home = sample["home_TEAM_ABBREVIATION"]
    date = str(pd.Timestamp(sample["GAME_DATE"]).date())

    result, rec = runner.execute("find_games", {"team": home, "date": date})
    assert rec["valid"] and "games" in result, result
    game_id = result["games"][0]["game_id"]
    assert game_id == sample["GAME_ID"], (game_id, sample["GAME_ID"])
    print(f"find_games ok: using {game_id} ({home}, {date})")

    # ID discipline
    _, rec = runner.execute("get_report", {"game_id": "0022499999"})
    assert not rec["valid"], "an ID never returned by find_games must be rejected"
    print("unknown ID rejected:", rec["error"])

    result, _ = runner.execute("find_games", {"team": "Los Angeles"})
    assert "ambiguous" in result.get("error", ""), result
    print("ambiguity:", result["error"])

    result, _ = runner.execute("find_games", {"team": home, "date": "1999-01-01"})
    assert "no game found" in result.get("error", ""), result
    print("no-game error:", result["error"])

    # Structure of the facts view
    view = runner._view(game_id)
    assert set(view["facts"]) == set(SECTIONS), (sorted(view["facts"]), SECTIONS)
    print("facts sections match SECTIONS:", sorted(view["facts"]))

    # Every section must return data, not an error
    print("\nResult sizes (chars; roughly 4 chars per token, budget is 8192 tokens total):")
    for section in SECTIONS:
        r, _ = runner.execute("get_facts", {"game_id": game_id, "section": section})
        assert "error" not in r, (section, r)
        assert r["facts"], f"{section} returned no facts"
        print(f"  get_facts[{section}]: {len(result_to_message(r))}")
    r, _ = runner.execute("get_report", {"game_id": game_id})
    assert "error" not in r, r
    print(f"  get_report: {len(result_to_message(r))}")

    # window filter: 4 sentences (4 metrics) for one window, integer accepted, wrong section rejected
    r, rec = runner.execute("get_facts", {"game_id": game_id, "section": "form", "window": 5})
    assert rec["valid"] and "error" not in r, r
    assert len(r["facts"]) == 4 and all(s.startswith("Last 5 ") for s in r["facts"]), r["facts"]
    r, _ = runner.execute("get_facts", {"game_id": game_id, "section": "market", "window": "5"})
    assert "error" in r, "window on a non-form section must be rejected"
    _, rec = runner.execute("get_facts", {"game_id": game_id, "section": "form", "window": "7"})
    assert not rec["valid"], "window outside the enum must be rejected"

    runner.begin_turn("Tell me about the Celtics")
    runner.known_ids.update({game_id, early_id_probe := "0022400077"})
    _, r1 = runner.execute("get_facts", {"game_id": game_id, "section": "market"})
    _, r2 = runner.execute("get_facts", {"game_id": "0022400077", "section": "market"})
    assert r1["valid"] and not r2["valid"], "second game in one question must be rejected"
    runner.begin_turn("x")

    # Early-season game: the warning must come through get_facts
    early_id = "0022400077"
    runner.note_user_text(early_id)
    r, _ = runner.execute("get_facts", {"game_id": early_id, "section": "form"})
    assert "error" not in r, r
    print("\nearly-season keys:", sorted(r))
    assert "required warning" in r, "early-season warning missing from get_facts"

    print("\nall tool self-checks passed")