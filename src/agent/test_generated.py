# src/agent/test_generated.py
"""
Generated clean-vs-corrupted answers over real games.
  clean answers  -> must produce ZERO FAIL findings (false positives are bugs)
  corrupted ones -> must produce at least one FAIL (swapped values, wrong leader)

Run:
    python -m src.agent.test_generated [n_games]
"""

import json
import random
import sys

from src.agent.checker import Trace, build_evidence, check_number_grounding
from src.agent.claims import check_claims
from src.agent.fact_parser import parse_text
from src.agent.tools import ToolRunner, load_games_df


def findings(text, tool_json):
    ev = build_evidence(Trace("gen", "", "", [tool_json], text))
    return check_number_grounding(text, ev) + check_claims(text, ev)


def has_fail(fs):
    return any(f.severity == "FAIL" for f in fs)


def main():
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = random.Random(0)
    df = load_games_df()
    runner = ToolRunner(df)
    names = {}
    for side in ("home", "away"):
        names.update(dict(zip(df[f"{side}_TEAM_ABBREVIATION"], df[f"{side}_TEAM_NAME"])))
    nm = lambda t: rng.choice([t, names[t]])

    clean_n = clean_bad = mut_n = mut_missed = 0
    bad_examples, missed_examples = [], []

    for gid in rng.sample(df["GAME_ID"].tolist(), n_games):
        view = runner._view(gid)
        sentences = [s for sec in view["facts"].values() for s in sec]
        p = parse_text("\n".join(sentences))
        tool_json = json.dumps({"game_id": gid, "game": view["game"], "facts": sentences}, ensure_ascii=False)

        clean, corrupt = [], []
        for it in p.items:
            if len(it.values) != 2 or it.kind == "split":
                continue
            (t1, a), (t2, b) = it.values.items()
            fmt = (lambda v: f"{int(v)}") if it.metric in ("implied probability", "rest days") else (lambda v: f"{v:.1f}")
            n1, n2 = nm(t1), nm(t2)
            w = f"the last {it.window} games" if it.window else ""

            if it.metric == "implied probability":
                tpl = [lambda x, y: f"{n1} has a {x}% implied probability and {n2} has {y}%.",
                       lambda x, y: f"The market gives {x}% for {n1} and {y}% for {n2}.",
                       lambda x, y: f"{n1} is at {x}%, {n2} at {y}%."]
            elif it.metric == "rest days":
                tpl = [lambda x, y: f"{n1} had {x} rest days and {n2} had {y}.",
                       lambda x, y: f"{x} rest days for {n1} and {y} for {n2}."]
            elif it.kind == "form":
                tpl = [lambda x, y: f"In {w}, {n1} has a {it.metric} of {x} and {n2} has {y}.",
                       lambda x, y: f"The {it.metric} in {w} is {x} for {n1} and {y} for {n2}.",
                       lambda x, y: f"Over {w}, {n1} {x} and {n2} {y} in {it.metric}."]
            else:
                continue

            for t in tpl:
                clean.append(t(fmt(a), fmt(b)))
                if abs(a - b) > 0.2:
                    corrupt.append(t(fmt(b), fmt(a)))        # values swapped between teams

            if it.kind == "form" and it.leader and it.metric != "pace" and it.gap and it.gap > 0.5:
                winner = it.leader
                loser = t2 if winner == t1 else t1
                clean.append(f"{nm(winner)} leads by {it.gap:.1f} in {it.metric} over {w}.")
                corrupt.append(f"{nm(loser)} leads in {it.metric} over {w}.")      # reversed leader

        for text in clean:
            clean_n += 1
            fs = findings(text, tool_json)
            if has_fail(fs):
                clean_bad += 1
                if len(bad_examples) < 10:
                    bad_examples.append((gid, text, [f.detail for f in fs if f.severity == "FAIL"]))
        for text in corrupt:
            mut_n += 1
            if not has_fail(findings(text, tool_json)):
                mut_missed += 1
                if len(missed_examples) < 10:
                    missed_examples.append((gid, text))

    print(f"clean answers: {clean_n}, false FAILs: {clean_bad}")
    for ex in bad_examples:
        print("  FALSE POSITIVE", ex)
    detected = 1 - mut_missed / max(mut_n, 1)
    print(f"corrupted answers: {mut_n}, missed: {mut_missed} (detection {detected:.1%})")
    for ex in missed_examples:
        print("  MISSED", ex)
    ok = clean_bad == 0 and detected >= 0.9
    print("\nGENERATED TEST", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()