import json
r = json.load(open("data/results/question_runs/multi_followups_run0.json"))[0]
print(r["first_answer"]); print("---"); print(r["retry_answer"]); print("---")
for f in r["first_pass_findings"]: print(f["detail"], "|", f["snippet"])