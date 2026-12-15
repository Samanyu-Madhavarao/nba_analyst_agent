import json
import pandas as pd

from src.prediction.logistic_regression import FEATURE_PATH
from src.prediction.predict import predict_game
from src.llm.formatting import (
    pick_leader, add_leaders, prepare_for_llm, check_no_difference_keys,
)

df = pd.read_parquet(FEATURE_PATH)

# --- 1. pick_leader unit checks ---
assert pick_leader(105.1, 112.2, "lower", "MIA", "DET") == "MIA"
assert pick_leader(-3.7, -6.8, "higher", "MIA", "DET") == "MIA"
assert pick_leader(-9.8, -4.1, "higher", "MIA", "DET") == "DET"
assert pick_leader(110.0, 110.04, "higher", "MIA", "DET") == "even"
try:
    pick_leader(1, 2, "sideways", "MIA", "DET")
    raise SystemExit("FAIL: expected ValueError for bad rule")
except ValueError:
    pass
print("pick_leader checks passed")

# --- 2. MIA vs DET: the game the local model got wrong ---
mia = predict_game("0021600509", df)
before = json.dumps(mia, sort_keys=True)
out = add_leaders(mia)
form = out["context"]["form"]
assert form["last_10"]["defensive_rating"]["leader"] == "MIA"
assert form["last_5"]["net_rating"]["leader"] == "MIA"
assert form["last_3"]["net_rating"]["leader"] == "DET"
print("MIA vs DET leaders correct")

# --- 3. LAL vs GSW ---
lal = predict_game("0022200964", df)
form = add_leaders(lal)["context"]["form"]
assert form["last_10"]["defensive_rating"]["leader"] == "LAL"
assert form["last_5"]["defensive_rating"]["leader"] == "GSW"
print("LAL vs GSW leaders correct")

# --- 4. Structure checks on the full pipeline ---
prepared = prepare_for_llm(mia)
assert check_no_difference_keys(prepared), "a difference key survived"
assert not check_no_difference_keys(mia), "helper is broken: original has difference keys"
assert json.dumps(mia, sort_keys=True) == before, "original prediction was modified"
dumped = json.dumps(prepared)
assert "-0.0" not in dumped
for window in ("last_10", "last_5", "last_3"):
    for stat in ("net_rating", "offensive_rating", "defensive_rating"):
        e = prepared["context"]["form"][window][stat]
        assert e["gap"] >= 0
        assert e["leader"] in ("MIA", "DET", "even")
    assert "leader" not in prepared["context"]["form"][window]["pace"]
print("structure checks passed")

# --- 5. Probabilities at 2 decimals (needs the DECIMALS_BY_KEY edit) ---
assert prepared["market"]["home_implied_prob"] == 0.30
assert prepared["market"]["away_implied_prob"] == 0.70
print("probability rounding correct")

# --- 6. Sweep: every game builds and has valid leaders ---
for gid in df["GAME_ID"]:
    p = predict_game(gid, df)
    out = prepare_for_llm(p)
    assert check_no_difference_keys(out)
    allowed = {p["home_team"], p["away_team"], "even"}
    for w in out["context"]["form"].values():
        for stat in ("net_rating", "offensive_rating", "defensive_rating"):
            assert w[stat]["leader"] in allowed
    json.dumps(out)
print(f"sweep passed for {len(df)} games")

print("\nALL CHECKS PASSED")