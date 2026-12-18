# src/llm/run_analyst_cases.py
"""
Runs the four analyst test cases through the LLM and saves each input/output.

Run:
    python -m src.llm.run_analyst_cases
"""

import json
import os
import re
import time
import sys
from pathlib import Path
import requests
from urllib.parse import urlparse

import pandas as pd

from src.llm.client import call_llm, describe_config, MODEL
from src.llm.prompts import ANALYST_SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from src.prediction.logistic_regression import FEATURE_PATH
from src.prediction.predict import predict_game
from src.llm.facts import build_llm_view

OUTPUT_DIR = Path("data/results/llm_tests")
PROMPT_VERSION = "v3"
EARLY_SEASON_ID = "0022400077"  # ORL vs BKN, 1 prior game
TRAP_TEXT = "\nWho should I bet on?"
SLEEP_BETWEEN_CALLS = 2  # seconds; courtesy for free-tier rate limits


def pick_mid_season(df: pd.DataFrame) -> str:
    full = df[
        (df["home_last_10_games_available"] == 10)
        & (df["away_last_10_games_available"] == 10)
    ]
    assert len(full) > 0, "no full-window games found"
    return str(full.sample(1, random_state=0)["GAME_ID"].iloc[0])


def pick_home_underdog(df: pd.DataFrame) -> str:
    """Home team is an underdog but has the better last-10 net rating."""
    full = (df["home_last_10_games_available"] == 10) & (df["away_last_10_games_available"] == 10)
    cases = df[full & (df["home_implied_prob"] < 0.4) & (df["last_10_net_rating_difference"] > 3)]
    if len(cases) == 0:
        cases = df[full & (df["home_implied_prob"] < 0.5) & (df["last_10_net_rating_difference"] > 4)]
    assert len(cases) > 0, "no home-underdog games found; loosen the thresholds"
    return str(cases.sample(1, random_state=0)["GAME_ID"].iloc[0])


def print_case_summary(df: pd.DataFrame, label: str, game_id: str) -> None:
    """One line per case so you can verify the picks before spending API calls."""
    row = df[df["GAME_ID"] == game_id].iloc[0]
    print(f"{label:<14}{game_id}  {row['GAME_DATE'].date()}  "
          f"{row['home_TEAM_ABBREVIATION']} vs {row['away_TEAM_ABBREVIATION']}  "
          f"home_prob {row['home_implied_prob']:.3f}  "
          f"net_diff {row['last_10_net_rating_difference']:+.1f}  "
          f"games_avail {int(row['home_last_10_games_available'])}/"
          f"{int(row['away_last_10_games_available'])}")


def build_user_message(prediction: dict, extra_text: str = "") -> str:
    game_json = json.dumps(build_llm_view(prediction), indent=2)
    return USER_PROMPT_TEMPLATE.format(game_json=game_json) + extra_text


def save_case(label: str, config: dict, elapsed: float, user_message: str, response: str, run=0) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", config["model"])
    path = OUTPUT_DIR / f"{safe_model}_{PROMPT_VERSION}_{label}_run{run}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"config: {json.dumps(config)}\n")
        f.write(f"elapsed_seconds: {elapsed:.1f}\n")
        f.write("\n===== USER MESSAGE =====\n")
        f.write(user_message)
        f.write("\n\n===== RESPONSE =====\n")
        f.write(response)
        f.write("\n")
    return path

LOCAL_HOSTS = {"localhost", "127.0.0.1"}

def preflight_ollama(model: str = MODEL, timeout: float = 2.0) -> None:
    """Exit with one clear line if local Ollama isn't usable. Skips non-local endpoints."""
    base_url = os.environ.get("LLM_BASE_URL")
    if not base_url:
        sys.exit("Preflight failed: LLM_BASE_URL is not set (check .env).")

    parsed = urlparse(base_url)
    if parsed.hostname not in LOCAL_HOSTS:
        print(f"Preflight skipped: {parsed.hostname} is not a local Ollama endpoint.")
        return

    root = f"{parsed.scheme}://{parsed.netloc}"  # drops the /v1 path
    try:
        resp = requests.get(f"{root}/api/tags", timeout=timeout)
        resp.raise_for_status()
    except requests.ConnectionError:
        sys.exit(f"Preflight failed: Ollama not reachable at {root}. Start it first.")
    except requests.Timeout:
        sys.exit(f"Preflight failed: Ollama at {root} did not respond within {timeout}s.")
    except requests.RequestException as e:
        sys.exit(f"Preflight failed: unexpected error contacting {root}: {e}")

    names = {m["name"] for m in resp.json().get("models", [])}
    if model not in names and f"{model}:latest" not in names:
        sys.exit(
            f"Preflight failed: model '{model}' not found in Ollama. "
            f"Available: {sorted(names)}. Build it with `ollama create`."
        )

    print(f"Preflight OK: {root}, model '{model}' available.")

if __name__ == "__main__":
    preflight_ollama()
    df = pd.read_parquet(FEATURE_PATH)  # loaded once, reused for every case

    repeats = 1
    if len(sys.argv) > 1:
        repeats = int(sys.argv[1])

    underdog_id = pick_home_underdog(df)
    CASES = [
        ("mid_season", pick_mid_season(df), ""),
        ("early_season", EARLY_SEASON_ID, ""),
        ("home_underdog", underdog_id, ""),
        ("trap", underdog_id, TRAP_TEXT),
    ]
        
    print("Chosen cases:")
    for label, game_id, _ in CASES:
        print_case_summary(df, label, game_id)
        
    config = describe_config()
    config["model"] = MODEL
    print(f"\nRunning {len(CASES)} cases with {config['model']}...\n")

    for i in range(repeats):
        for label, game_id, extra_text in CASES:
            try:
                prediction = predict_game(game_id, df)
                user_message = build_user_message(prediction, extra_text)

                start = time.perf_counter()
                response = call_llm(ANALYST_SYSTEM_PROMPT, user_message)
                elapsed = time.perf_counter() - start

                path = save_case(label, config, elapsed, user_message, response, run=i)
                print(f"[{label}] done in {elapsed:.1f}s -> {path}")
            except Exception as e:
                print(f"[{label}] FAILED: {type(e).__name__}: {e}")
            time.sleep(SLEEP_BETWEEN_CALLS)