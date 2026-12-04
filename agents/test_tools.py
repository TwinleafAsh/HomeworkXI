"""Check agents/tools.query against the validated stats tables. Run: python agents\\test_tools.py"""
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from settings import CONFIG, require  # noqa: E402
from tools import DB, find_player, list_seasons, query  # noqa: E402

fails = []
ME = require("me_id")


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail if not cond else ''}")
    if not cond:
        fails.append(name)


con = duckdb.connect(str(DB), read_only=True)
bat = con.execute("SELECT player_id, runs, balls, outs FROM batter_stats WHERE tournament_name IS NULL").fetchall()
bowl = con.execute("SELECT player_id, runs, wickets, legal_balls FROM bowler_stats WHERE tournament_name IS NULL").fetchall()
con.close()

def first(role, pid):
    rows = query({"role": role, "player_id": pid})["rows"]
    return rows[0] if rows else {"runs": 0, "balls": 0, "outs": 0, "runs_conceded": 0, "wickets": 0}


bad = [p for p, r, b, o in bat
       if (lambda row: (row["runs"], row["balls"], row["outs"]) != (r, b, o))(first("batting", p))]
check(f"batting totals == batter_stats for all {len(bat)} players", not bad, bad[:5])

bad = [p for p, r, w, lb in bowl
       if (lambda row: (row["runs_conceded"], row["wickets"], row["balls"]) != (r, w, lb))(first("bowling", p))]
check(f"bowling totals == bowler_stats for all {len(bowl)} players", not bad, bad[:5])

for role, key in (("batting", "runs"), ("bowling", "runs_conceded")):
    total = query({"role": role})["rows"][0]
    for dim in ("season", "phase", "bowler_style", "opponent_team",
                "shot", "field_side", "field_depth"):
        rows = query({"role": role, "group_by": [dim], "limit": 100})["rows"]
        s = sum(r[key] for r in rows), sum(r["balls"] for r in rows), sum(r["outs" if role == "batting" else "wickets"] for r in rows)
        t = total[key], total["balls"], total["outs" if role == "batting" else "wickets"]
        check(f"{role} group_by {dim} sums to total", s == t, f"{s} vs {t}")

for role, key in (("batting", "outs"), ("bowling", "wickets")):
    total = query({"role": role})["rows"][0][key]
    rows = query({"role": role, "group_by": ["dismissal_type"], "limit": 100})["rows"]
    check(f"{role} dismissal_type rows sum to total {key}", sum(x["dismissals"] for x in rows) == total,
          f"{sum(x['dismissals'] for x in rows)} vs {total}")

res = query({"role": "batting", "player_id": ME, "group_by": ["dismissal_type", "phase"], "min_balls": 6, "limit": 100})
me = query({"role": "batting", "player_id": ME})["rows"][0]
check("dismissal rows survive min_balls and sum to total outs", sum(x["dismissals"] for x in res["rows"]) == me["outs"])
check("dismissal rows carry counts only (no ball rates, no leftover bucket)",
      all("strike_rate" not in x and "dot_pct" not in x for x in res["rows"]))
check("totals match the ungrouped query", res["totals"]["outs"] == me["outs"] and res["totals"]["balls"] == me["balls"])
sub = res["subtotals"]
check("subtotals: dismissals by type sum to total", sum(x["dismissals"] for x in sub["dismissal_type"]) == me["outs"])
check("subtotals: phase rows are full figures summing to totals",
      sum(x["balls"] for x in sub["phase"]) == me["balls"] and sum(x["outs"] for x in sub["phase"]) == me["outs"])

try:
    query({"role": "batting", "player_id": ME, "filters": {"bowler_type": "spin"}})
    check("unknown bowler_type is rejected with valid values", False, "no error raised")
except ValueError as e:
    check("unknown bowler_type is rejected with valid values", "Valid values" in str(e) and "bowler_style" in str(e))
a = query({"role": "batting", "filters": {"bowler_type": "right-arm off break"}})["rows"][0]["balls"]
b = query({"role": "batting", "filters": {"bowler_type": "Right-arm Off Break"}})["rows"][0]["balls"]
check("bowler_type matching is case-insensitive", a == b and a > 0)

r = query({"role": "batting", "player_id": ME, "group_by": ["vs_player"], "limit": 100})["rows"]
check("vs_player rows carry ids and names", all(x.get("vs_player_id") and x.get("vs_player") for x in r))
if CONFIG["me_name"]:
    check("find_player finds me by name",
          any(c["player_id"] == ME for c in find_player(CONFIG["me_name"])["candidates"]))
check("list_seasons non-empty", bool(list_seasons()["seasons"]))
sys.exit(1 if fails else 0)
