"""Reconcile deliveries (from commentary) with scorecard tables. Exit 1 on hard failures.

Run after build.py:  python parse\\validate.py [--show N]
"""
import argparse
import sys
from pathlib import Path

import duckdb

DB = Path(__file__).resolve().parent.parent / "db" / "cricket.duckdb"

CHECKS = {
    # name: (hard?, SQL returning mismatching rows only)
    "innings total runs": (True, """
        SELECT i.match_id, i.inning, i.total_run AS card, d.runs + i.penalty_run AS ours
        FROM innings i JOIN (SELECT match_id, inning, SUM(runs_bat + extra_runs) runs
                             FROM deliveries GROUP BY ALL) d USING (match_id, inning)
        WHERE i.total_run <> d.runs + i.penalty_run"""),
    "innings extras": (True, """
        SELECT i.match_id, i.inning, i.total_extra AS card, d.x AS ours, i.extras_summary
        FROM innings i JOIN (SELECT match_id, inning, SUM(extra_runs) x FROM deliveries GROUP BY ALL) d
        USING (match_id, inning) WHERE i.total_extra <> d.x"""),
    "innings wickets": (True, """
        SELECT i.match_id, i.inning, i.total_wicket AS card, d.w AS ours
        FROM innings i JOIN (SELECT match_id, inning, SUM(is_wicket::INT) w FROM deliveries GROUP BY ALL) d
        USING (match_id, inning) WHERE i.total_wicket <> d.w"""),
    "innings legal balls": (True, """
        SELECT i.match_id, i.inning, i.overs_played, i.legal_balls AS card, d.lb AS ours
        FROM innings i JOIN (SELECT match_id, inning, SUM(is_legal::INT) lb FROM deliveries GROUP BY ALL) d
        USING (match_id, inning) WHERE i.legal_balls <> d.lb"""),
    "innings with commentary": (True, """
        SELECT i.match_id, i.inning FROM innings i
        WHERE NOT EXISTS (SELECT 1 FROM deliveries d WHERE d.match_id=i.match_id AND d.inning=i.inning)"""),
    "unmapped player ids": (True, """
        SELECT match_id, inning, ball_label, bowler_name, bowler_id, batter_name, batter_id
        FROM deliveries WHERE bowler_id IS NULL OR batter_id IS NULL"""),
    # Some (older) source scorecards count a retirement entry as a ball faced; the innings
    # ball count does not. We don't (it is not a delivery), so allow card - ours in [0, retirements].
    "batter runs/balls/4s/6s": (True, """
        WITH d AS (SELECT match_id, inning, batter_id player_id, SUM(runs_bat) r,
                          SUM(batter_faced::INT) b, SUM(is_four::INT) f, SUM(is_six::INT) s,
                          SUM((NOT is_ball AND wicket_type ILIKE 'retired%')::INT) ret
                   FROM deliveries GROUP BY ALL)
        SELECT bt.match_id, bt.inning, bt.name, bt.runs, d.r, bt.balls, d.b, d.ret, bt.fours, d.f, bt.sixes, d.s
        FROM batting bt LEFT JOIN d USING (match_id, inning, player_id)
        WHERE COALESCE(d.r,0)<>bt.runs
           OR bt.balls - COALESCE(d.b,0) NOT BETWEEN 0 AND COALESCE(d.ret,0)
           OR COALESCE(d.f,0)<>bt.fours OR COALESCE(d.s,0)<>bt.sixes"""),
    "batter balls: scorecard counted retirement as a ball (info)": (False, """
        WITH d AS (SELECT match_id, inning, batter_id player_id, SUM(batter_faced::INT) b
                   FROM deliveries GROUP BY ALL)
        SELECT bt.match_id, bt.inning, bt.name, bt.balls card, d.b ours
        FROM batting bt JOIN d USING (match_id, inning, player_id) WHERE bt.balls <> d.b"""),
    "batter dismissals": (True, """
        WITH d AS (SELECT match_id, inning, player_out_id player_id, COUNT(*) n
                   FROM deliveries WHERE is_wicket GROUP BY ALL)
        SELECT bt.match_id, bt.inning, bt.name, bt.how_out, bt.is_out, COALESCE(d.n,0) ours
        FROM batting bt LEFT JOIN d USING (match_id, inning, player_id)
        WHERE bt.is_out <> (COALESCE(d.n,0) > 0)"""),
    "bowler balls/runs/wkts": (True, """
        WITH d AS (SELECT match_id, inning, bowler_id player_id, SUM(is_legal::INT) lb,
                          SUM(bowler_runs) r, SUM(bowler_credited::INT) w
                   FROM deliveries GROUP BY ALL)
        SELECT bw.match_id, bw.inning, bw.name, bw.overs, bw.legal_balls, d.lb, bw.runs, d.r, bw.wickets, d.w
        FROM bowling bw LEFT JOIN d USING (match_id, inning, player_id)
        WHERE COALESCE(d.lb,0)<>bw.legal_balls OR COALESCE(d.r,0)<>bw.runs OR COALESCE(d.w,0)<>bw.wickets"""),
    "bowler wides/no-balls (count)": (False, """
        WITH d AS (SELECT match_id, inning, bowler_id player_id,
                          SUM((extra_type LIKE 'WD%')::INT) wd, SUM((extra_type LIKE 'NB%')::INT) nb
                   FROM deliveries GROUP BY ALL)
        SELECT bw.match_id, bw.inning, bw.name, bw.wides, d.wd, bw.noballs, d.nb
        FROM bowling bw LEFT JOIN d USING (match_id, inning, player_id)
        WHERE COALESCE(d.wd,0)<>bw.wides OR COALESCE(d.nb,0)<>bw.noballs"""),
    "bowler dots (info: source's own definition)": (False, """
        WITH d AS (SELECT match_id, inning, bowler_id player_id,
                          SUM((is_legal AND bowler_runs=0)::INT) dots
                   FROM deliveries GROUP BY ALL)
        SELECT bw.match_id, bw.inning, bw.name, bw.dots card, d.dots ours
        FROM bowling bw LEFT JOIN d USING (match_id, inning, player_id) WHERE bw.dots <> d.dots"""),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=8, help="mismatching rows to print per check")
    args = ap.parse_args()
    con = duckdb.connect(str(DB), read_only=True)
    n_inn = con.execute("SELECT COUNT(*) FROM innings").fetchone()[0]
    n_del = con.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0]
    print(f"{n_inn} innings, {n_del} deliveries\n")
    hard_fail = False
    for name, (hard, sql) in CHECKS.items():
        df = con.execute(sql).df()
        ok = df.empty
        hard_fail |= hard and not ok
        tag = "PASS" if ok else ("FAIL" if hard else "WARN")
        print(f"[{tag}] {name}: {len(df)} mismatches")
        if not ok:
            print(df.head(args.show).to_string(index=False), "\n")
    issues = con.execute("SELECT COUNT(*) FROM parse_issues").fetchone()[0]
    print(f"\nparse_issues table: {issues} rows")
    sys.exit(1 if hard_fail else 0)


if __name__ == "__main__":
    main()
