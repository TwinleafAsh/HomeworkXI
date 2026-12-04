"""Compute player stats from parsed tables (deterministic SQL, no LLM).

Run after parse:  python stats\\build_stats.py
Creates in db/cricket.duckdb:
  player_alias      duplicate-profile merges, from raw/player_aliases.csv (alias_id,canonical_id)
  dl                view: deliveries with canonical ids + phase
  player_teams      every (player, team, match) appearance incl. did-not-bat
  batter_stats      per player, per tournament + all (tournament_name NULL = all)
  bowler_stats      same, for bowling
  batter_phase      per player x phase (powerplay / middle / death), all matches
  bowler_phase      same, for bowling
  matchups          batter x bowler: balls, runs, outs, dots, 4s, 6s, SR; evidence weak if < 6 balls
Scoring rules: CLAUDE.md. Rates are left unrounded here; round only when displaying.
"""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "db" / "cricket.duckdb"
ALIASES = ROOT / "raw" / "player_aliases.csv"  # private: raw/ is gitignored

WEAK_BALLS = 6
PP_OVERS, DEATH_OVERS = 6, 5

SQL = f"""
CREATE OR REPLACE VIEW dl AS
SELECT d.*,
       m.tournament_name,
       COALESCE(a1.canonical_id, d.batter_id)     AS bat,
       COALESCE(a2.canonical_id, d.bowler_id)     AS bowl,
       COALESCE(a3.canonical_id, d.player_out_id) AS out_id,
       CASE WHEN d.over < {PP_OVERS} THEN 'powerplay'
            WHEN d.over >= COALESCE(m.overs, 20) - {DEATH_OVERS} THEN 'death'
            ELSE 'middle' END AS phase,
       m.start_datetime, m.ground_name,
       bt.team_name AS batting_team, bw_t.team_name AS bowling_team,
       pw.bowling_type,
       CASE WHEN pw.bowling_type IS NULL THEN NULL
            WHEN regexp_matches(lower(pw.bowling_type), 'break|orthodox|chinaman|spin|googly') THEN 'spin'
            ELSE 'pace' END AS bowler_style,
       CASE WHEN pw.bowling_type IS NULL THEN NULL
            WHEN lower(pw.bowling_type) LIKE '%left%' THEN 'left-arm' ELSE 'right-arm' END AS bowler_arm,
       pb.batting_hand AS batter_hand
FROM deliveries d
JOIN matches m USING (match_id)
LEFT JOIN (SELECT DISTINCT match_id, team_id, team_name FROM innings) bt
       ON bt.match_id = d.match_id AND bt.team_id = d.batting_team_id
LEFT JOIN (SELECT DISTINCT match_id, team_id, team_name FROM innings) bw_t
       ON bw_t.match_id = d.match_id AND bw_t.team_id = d.bowling_team_id
LEFT JOIN players pw ON pw.player_id = d.bowler_id
LEFT JOIN players pb ON pb.player_id = d.batter_id
LEFT JOIN player_alias a1 ON a1.alias_id = d.batter_id
LEFT JOIN player_alias a2 ON a2.alias_id = d.bowler_id
LEFT JOIN player_alias a3 ON a3.alias_id = d.player_out_id
WHERE NOT d.is_super_over;

CREATE OR REPLACE TABLE player_teams AS
SELECT DISTINCT COALESCE(a.canonical_id, s.player_id) AS player_id, s.team_id, t.team_name,
       s.match_id, m.tournament_name, m.start_datetime
FROM squads s
JOIN matches m USING (match_id)
LEFT JOIN (SELECT DISTINCT match_id, team_id, team_name FROM innings) t USING (match_id, team_id)
LEFT JOIN player_alias a ON a.alias_id = s.player_id;

-- Batting. Innings / not outs / high score from the scorecard (validated equal to deliveries);
-- balls, dots, boundaries from deliveries. Balls faced = legal + no-balls (not wides).
-- Batter dot = legal ball with 0 off the bat.
CREATE OR REPLACE TABLE batter_stats AS
WITH bi AS (
    SELECT COALESCE(a.canonical_id, b.player_id) AS pid, m.tournament_name, b.*
    FROM batting b JOIN matches m USING (match_id)
    JOIN innings i ON i.match_id = b.match_id AND i.inning = b.inning AND NOT i.is_super_over
    LEFT JOIN player_alias a ON a.alias_id = b.player_id),
inn AS (
    SELECT pid, tournament_name, COUNT(*) AS innings, SUM(is_out::INT) AS outs,
           COUNT(*) - SUM(is_out::INT) AS not_outs, MAX(runs) AS high_score,
           SUM((runs >= 30)::INT) AS scores_30_plus
    FROM bi GROUP BY GROUPING SETS ((pid, tournament_name), (pid))),
del AS (
    SELECT bat AS pid, tournament_name, SUM(runs_bat) AS runs, SUM(batter_faced::INT) AS balls,
           SUM((is_legal AND runs_bat = 0)::INT) AS dots,
           SUM(is_four::INT) AS fours, SUM(is_six::INT) AS sixes
    FROM dl GROUP BY GROUPING SETS ((bat, tournament_name), (bat)))
SELECT inn.pid AS player_id, p.name, inn.tournament_name, inn.innings, inn.outs, inn.not_outs,
       COALESCE(del.runs, 0) AS runs, COALESCE(del.balls, 0) AS balls, inn.high_score, inn.scores_30_plus,
       COALESCE(del.fours, 0) AS fours, COALESCE(del.sixes, 0) AS sixes, COALESCE(del.dots, 0) AS dots,
       CASE WHEN inn.outs > 0 THEN del.runs / inn.outs END AS average,       -- NULL = no dismissals
       CASE WHEN del.balls > 0 THEN 100.0 * del.runs / del.balls END AS strike_rate,
       CASE WHEN del.balls > 0 THEN 100.0 * del.dots / del.balls END AS dot_pct,
       CASE WHEN del.balls > 0 THEN 100.0 * (del.fours + del.sixes) / del.balls END AS boundary_pct
FROM inn
LEFT JOIN del ON del.pid = inn.pid AND del.tournament_name IS NOT DISTINCT FROM inn.tournament_name
LEFT JOIN players p ON p.player_id = inn.pid;

-- Bowling. Runs conceded exclude byes/leg-byes; wickets exclude run outs/retirements.
-- Bowler dot = legal ball with 0 conceded by the bowler. Economy uses legal balls, never "3.4" overs.
CREATE OR REPLACE TABLE bowler_stats AS
SELECT d.bowl AS player_id, p.name, d.tournament_name,
       COUNT(DISTINCT (d.match_id, d.inning)) AS innings,
       SUM(is_legal::INT) AS legal_balls,
       (SUM(is_legal::INT) // 6)::VARCHAR || '.' || (SUM(is_legal::INT) % 6)::VARCHAR AS overs,
       SUM(bowler_runs) AS runs, SUM(bowler_credited::INT) AS wickets,
       SUM((is_legal AND bowler_runs = 0)::INT) AS dots,
       SUM(is_four::INT) AS fours_conceded, SUM(is_six::INT) AS sixes_conceded,
       SUM((extra_type LIKE 'WD%')::INT) AS wides, SUM((extra_type LIKE 'NB%')::INT) AS noballs,
       CASE WHEN SUM(is_legal::INT) > 0 THEN 6.0 * SUM(bowler_runs) / SUM(is_legal::INT) END AS economy,
       CASE WHEN SUM(bowler_credited::INT) > 0 THEN SUM(bowler_runs) / SUM(bowler_credited::INT) END AS average,
       CASE WHEN SUM(bowler_credited::INT) > 0 THEN SUM(is_legal::INT) / SUM(bowler_credited::INT) END AS strike_rate,
       CASE WHEN SUM(is_legal::INT) > 0 THEN 100.0 * SUM((is_legal AND bowler_runs = 0)::INT) / SUM(is_legal::INT) END AS dot_pct
FROM dl d LEFT JOIN players p ON p.player_id = d.bowl
GROUP BY GROUPING SETS ((d.bowl, p.name, d.tournament_name), (d.bowl, p.name));

CREATE OR REPLACE TABLE batter_phase AS
SELECT bat AS player_id, phase, SUM(batter_faced::INT) AS balls, SUM(runs_bat) AS runs,
       SUM((is_wicket AND out_id = bat)::INT) AS outs,
       SUM((is_legal AND runs_bat = 0)::INT) AS dots,
       SUM((is_four OR is_six)::INT) AS boundaries,
       CASE WHEN SUM(batter_faced::INT) > 0 THEN 100.0 * SUM(runs_bat) / SUM(batter_faced::INT) END AS strike_rate
FROM dl GROUP BY ALL;

CREATE OR REPLACE TABLE bowler_phase AS
SELECT bowl AS player_id, phase, SUM(is_legal::INT) AS legal_balls, SUM(bowler_runs) AS runs,
       SUM(bowler_credited::INT) AS wickets, SUM((is_legal AND bowler_runs = 0)::INT) AS dots,
       CASE WHEN SUM(is_legal::INT) > 0 THEN 6.0 * SUM(bowler_runs) / SUM(is_legal::INT) END AS economy
FROM dl GROUP BY ALL;

-- Head to head. balls = balls faced by this batter from this bowler (wides listed separately).
CREATE OR REPLACE TABLE matchups AS
SELECT bat AS batter_id, pb.name AS batter, bowl AS bowler_id, pw.name AS bowler,
       COUNT(DISTINCT match_id) AS matches,
       SUM(batter_faced::INT) AS balls, SUM(runs_bat) AS runs,
       SUM((bowler_credited AND out_id = bat)::INT) AS outs,
       SUM((is_legal AND runs_bat = 0)::INT) AS dots,
       SUM(is_four::INT) AS fours, SUM(is_six::INT) AS sixes,
       SUM((extra_type LIKE 'WD%')::INT) AS wides,
       CASE WHEN SUM(batter_faced::INT) > 0 THEN 100.0 * SUM(runs_bat) / SUM(batter_faced::INT) END AS strike_rate,
       CASE WHEN SUM(batter_faced::INT) < {WEAK_BALLS} THEN 'weak' ELSE 'ok' END AS evidence
FROM dl
LEFT JOIN players pb ON pb.player_id = dl.bat
LEFT JOIN players pw ON pw.player_id = dl.bowl
GROUP BY ALL;
"""


def main():
    con = duckdb.connect(str(DB))
    if ALIASES.exists():
        con.execute(f"CREATE OR REPLACE TABLE player_alias AS "
                    f"SELECT alias_id::BIGINT alias_id, canonical_id::BIGINT canonical_id "
                    f"FROM read_csv('{ALIASES.as_posix()}', header=true)")
    else:
        con.execute("CREATE OR REPLACE TABLE player_alias (alias_id BIGINT, canonical_id BIGINT)")
    con.execute(SQL)
    for t in ("player_alias", "player_teams", "batter_stats", "bowler_stats",
              "batter_phase", "bowler_phase", "matchups"):
        print(f"{t:13s} {con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:6d} rows")
    con.close()


if __name__ == "__main__":
    main()
