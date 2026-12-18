# src/agent/run_checker.py
"""
Runs the answer checker over saved traces and prints a summary.

Run:
    python -m src.agent.run_checker [trace_dir]
Default dir: data/results/llm_tests/toolcall2_real

At temperature 0.1 most runs of a case are identical, so findings are grouped
by unique (case, answer) and show how many traces each one covers.
"""

import sys
from collections import defaultdict
from pathlib import Path

from src.agent.checker import check_trace, load_trace

DEFAULT_DIR = Path("data/results/llm_tests/toolcall2_real")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    directory = Path(args[0]) if args else DEFAULT_DIR
    files = sorted(directory.glob("*.json"))
    if not files:
        sys.exit(f"No .json traces found in {directory}")

    stats = defaultdict(lambda: {"traces": 0, "answers": set(), "fail": 0, "review": 0})
    groups = {}   # (case, final_text) -> {"count": n, "findings": [...]}
    skipped, unreadable = 0, 0

    for path in files:
        try:
            trace = load_trace(path)
        except Exception as e:
            unreadable += 1
            print(f"unreadable: {path.name}: {type(e).__name__}: {e}")
            continue
        if trace is None:
            skipped += 1
            continue

        findings = check_trace(trace)
        s = stats[trace.name]
        s["traces"] += 1
        s["answers"].add(trace.final_text)
        if any(f.severity == "FAIL" for f in findings):
            s["fail"] += 1
        elif findings:
            s["review"] += 1

        if findings:
            g = groups.setdefault((trace.name, trace.final_text), {"count": 0, "findings": findings})
            g["count"] += 1

    print(f"Scanned {len(files)} files in {directory} "
          f"({skipped} without a final answer, {unreadable} unreadable)\n")
    print(f"{'case':<28}{'traces':>8}{'unique':>8}{'FAIL':>6}{'REVIEW':>8}")
    print("-" * 58)
    for name in sorted(stats, key=lambda n: (len(n.split('_')[0]), n)):
        s = stats[name]
        print(f"{name:<28}{s['traces']:>8}{len(s['answers']):>8}{s['fail']:>6}{s['review']:>8}")

    if not groups:
        print("\nNo findings.")
        return

    print(f"\n{len(groups)} unique flagged answer(s):")
    for (name, text), g in sorted(groups.items()):
        print("\n" + "=" * 78)
        print(f"{name}  ({g['count']} trace(s))")
        print("-" * 78)
        print("ANSWER:\n  " + text.replace("\n", "\n  "))
        print("FINDINGS:")
        for f in g["findings"]:
            print(f"  [{f.severity}] {f.check}: {f.detail}")
            print(f"           {f.snippet}")


if __name__ == "__main__":
    main()