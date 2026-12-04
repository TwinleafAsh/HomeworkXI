"""Cross-check computed stats against scorecard sums. Exit 1 on any mismatch.

Run after build_stats.py:  python stats\\check_stats.py
Checks run on raw ids, so they hold whether or not aliases are merged.
"""
import sys
from pathlib import Path

import duckdb

DB = Path(__file__).resolve().parent.parent / "db" / "cricket.duckdb"

CHECKS = {
    "batter runs/balls/outs (all) == scorecard": """
        WITH card AS (SELECT COALESCE(a.canonical_id, player_id) pid, SUM(runs) r, SUM(balls) b,
                             SUM(fours) f, SUM(sixes) s, SUM(is_out::INT) o, COUNT(*) i
                      FROM batting JOIN innings USING (match_id, inning) LEFT JOIN player_alias a ON a.alias_id = player_id WHERE NOT is_super_over GROUP BY 1)
        , ret AS (SELECT bat pid, SUM((NOT is_ball AND wicket_type ILIKE 'retired%')::INT) n FROM dl GROUP BY 1)
        SELECT s.player_id, s.name, s.runs, card.r, s.balls, card.b, s.outs, card.o, s.innings, card.i
        FROM batter_stats s JOIN card ON card.pid = s.player_id LEFT JOIN ret ON ret.pid = s.player_id
        WHERE s.tournament_name IS NULL
          AND (s.runs <> card.r OR card.b - s.balls NOT BETWEEN 0 AND COALESCE(ret.n, 0)  -- see parse/validate.py
               OR s.outs <> card.o OR s.innings <> card.i
               OR s.fours <> card.f OR s.sixes <> card.s)""",
    "bowler balls/runs/wkts (all) == scorecard": """
        WITH card AS (SELECT COALESCE(a.canonical_id, player_id) pid, SUM(bowling.legal_balls) lb,
                             SUM(runs) r, SUM(wickets) w
                      FROM bowling JOIN innings USING (match_id, inning) LEFT JOIN player_alias a ON a.alias_id = player_id WHERE NOT is_super_over GROUP BY 1
                      HAVING SUM(bowling.legal_balls) > 0 OR SUM(runs) > 0 OR SUM(wickets) > 0)  -- skip 0-ball listings
        SELECT s.player_id, s.name, s.legal_balls, card.lb, s.runs, card.r, s.wickets, card.w
        FROM bowler_stats s FULL JOIN card ON card.pid = s.player_id
        WHERE s.tournament_name IS NULL OR s.player_id IS NULL
        EXCEPT
        SELECT s.player_id, s.name, s.legal_balls, card.lb, s.runs, card.r, s.wickets, card.w
        FROM bowler_stats s JOIN card ON card.pid = s.player_id
        WHERE s.tournament_name IS NULL AND s.legal_balls = card.lb AND s.runs = card.r AND s.wickets = card.w""",
    "per-tournament rows sum to all-time (batting)": """
        SELECT player_id, SUM(runs) FILTER (WHERE tournament_name IS NOT NULL) t,
               MAX(runs) FILTER (WHERE tournament_name IS NULL) a
        FROM batter_stats GROUP BY 1 HAVING t <> a""",
    "phases sum to totals (batting balls/runs)": """
        SELECT p.player_id, SUM(p.balls) pb, MAX(s.balls) sb, SUM(p.runs) pr, MAX(s.runs) sr
        FROM batter_phase p JOIN batter_stats s ON s.player_id = p.player_id AND s.tournament_name IS NULL
        GROUP BY 1 HAVING SUM(p.balls) <> MAX(s.balls) OR SUM(p.runs) <> MAX(s.runs)""",
    "phases sum to totals (bowling)": """
        SELECT p.player_id, SUM(p.legal_balls), MAX(s.legal_balls), SUM(p.runs), MAX(s.runs)
        FROM bowler_phase p JOIN bowler_stats s ON s.player_id = p.player_id AND s.tournament_name IS NULL
        GROUP BY 1 HAVING SUM(p.legal_balls) <> MAX(s.legal_balls) OR SUM(p.runs) <> MAX(s.runs)
                       OR SUM(p.wickets) <> MAX(s.wickets)""",
    "matchups sum to batter totals": """
        SELECT m.batter_id, SUM(m.balls), MAX(s.balls), SUM(m.runs), MAX(s.runs)
        FROM matchups m JOIN batter_stats s ON s.player_id = m.batter_id AND s.tournament_name IS NULL
        GROUP BY 1 HAVING SUM(m.balls) <> MAX(s.balls) OR SUM(m.runs) <> MAX(s.runs)""",
    "matchup outs == bowler wickets": """
        SELECT m.bowler_id, SUM(m.outs), MAX(s.wickets)
        FROM matchups m JOIN bowler_stats s ON s.player_id = m.bowler_id AND s.tournament_name IS NULL
        GROUP BY 1 HAVING SUM(m.outs) <> MAX(s.wickets)""",
}


def main():
    con = duckdb.connect(str(DB), read_only=True)
    bad = False
    for name, sql in CHECKS.items():
        df = con.execute(sql).df()
        bad |= not df.empty
        print(f"[{'PASS' if df.empty else 'FAIL'}] {name}: {len(df)} mismatches")
        if not df.empty:
            print(df.head(8).to_string(index=False), "\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

