"""Opposition + personal-matchup report from precomputed stats (deterministic, no LLM).

  python stats\\report.py --list                      teams per season
  python stats\\report.py --opponent <team_id>         by team_id
  python stats\\report.py --opponent "<name part>"     by name substring (latest season wins)
  options: --me <player_id>  --season "<season name>"   (--me defaults to me_id in config.local.json)

Writes out/opp_<team_id>.md. Squad = players listed for that team in the given season
(default: the latest season the team appears in). All stats are career-wide in our data.
"""
import argparse
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from settings import CONFIG  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "db" / "cricket.duckdb"
OUT = ROOT / "out"
ME = CONFIG["me_id"]
WEAK = 6


def fmt(v, dp=1):
    if v is None or v != v:  # None / NaN
        return "-"
    if isinstance(v, float):
        return f"{v:.{dp}f}" if v != int(v) or dp == 0 else (f"{int(v)}" if dp == 0 else f"{v:.{dp}f}")
    return str(v)


def table(rows: list[dict], cols: list[tuple[str, str, int]]) -> str:
    """cols: (key, header, dp). dp -1 = text / integer as-is."""
    if not rows:
        return "_none_\n"
    head = "| " + " | ".join(h for _, h, _ in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    body = []
    for r in rows:
        cells = []
        for k, _, dp in cols:
            v = r.get(k)
            if dp < 0:
                cells.append("-" if v is None or v != v else (str(int(v)) if isinstance(v, float) else str(v)))
            else:
                cells.append(fmt(float(v), dp) if v is not None and v == v else "-")
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *body]) + "\n"


def q(con, sql, params=()):
    df = con.execute(sql, params).df()
    return df.astype(object).where(df.notna(), None).to_dict("records")


def resolve_team(con, opp: str, season: str | None):
    teams = q(con, "SELECT DISTINCT team_id, team_name, tournament_name, MAX(start_datetime) AS last_seen "
                   "FROM player_teams GROUP BY ALL ORDER BY last_seen DESC")
    if season:
        teams = [t for t in teams if t["tournament_name"] == season]
    hits = [t for t in teams if str(t["team_id"]) == opp] or \
           [t for t in teams if opp.lower() in (t["team_name"] or "").lower()]
    if not hits:
        sys.exit(f"No team matches {opp!r}. Use --list.")
    names = {(h["team_id"], h["team_name"]) for h in hits}
    if len(names) > 1 and not opp.isdigit():
        print("Several teams match, using the most recent. Others:", sorted(names)[1:])
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponent")
    ap.add_argument("--season")
    ap.add_argument("--me", type=int, default=ME)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    con = duckdb.connect(str(DB), read_only=True)

    if a.list or not a.opponent:
        for t in q(con, "SELECT tournament_name, team_id, team_name, COUNT(DISTINCT match_id) matches "
                        "FROM player_teams GROUP BY ALL ORDER BY 1 DESC, 3"):
            print(f"{t['tournament_name']:12s} {t['team_id']:>10}  {t['team_name']}  ({t['matches']} matches)")
        return
    if a.me is None:
        ap.error("pass --me <player_id> or set me_id in config.local.json")

    team = resolve_team(con, a.opponent, a.season)
    tid, season = team["team_id"], team["tournament_name"]
    squad = q(con, "SELECT DISTINCT player_id FROM player_teams WHERE team_id = ? AND tournament_name = ?",
              (tid, season))
    ids = [r["player_id"] for r in squad]
    me_name = (q(con, "SELECT name FROM players WHERE player_id = ?", (a.me,)) or [{"name": str(a.me)}])[0]["name"]

    lg = q(con, """SELECT 100.0*SUM(runs_bat)/SUM(batter_faced::INT) sr,
                          6.0*SUM(bowler_runs)/SUM(is_legal::INT) econ,
                          100.0*SUM((is_legal AND bowler_runs=0)::INT)/SUM(is_legal::INT) dot_pct
                   FROM dl""")[0]

    in_list = "(" + ",".join(str(int(i)) for i in ids) + ")" if ids else "(NULL)"

    bowlers = q(con, f"""
        SELECT s.*, pp.economy pp_econ, md.economy mid_econ, dt.economy death_econ,
               m.balls vs_balls, m.runs vs_runs, m.outs vs_outs, m.strike_rate vs_sr, m.dots vs_dots, m.evidence
        FROM bowler_stats s
        LEFT JOIN bowler_phase pp ON pp.player_id = s.player_id AND pp.phase = 'powerplay'
        LEFT JOIN bowler_phase md ON md.player_id = s.player_id AND md.phase = 'middle'
        LEFT JOIN bowler_phase dt ON dt.player_id = s.player_id AND dt.phase = 'death'
        LEFT JOIN matchups m ON m.bowler_id = s.player_id AND m.batter_id = {a.me}
        WHERE s.tournament_name IS NULL AND s.player_id IN {in_list}
        ORDER BY s.legal_balls DESC""")
    batters = q(con, f"""
        SELECT s.*, pp.strike_rate pp_sr, md.strike_rate mid_sr, dt.strike_rate death_sr,
               m.balls vs_balls, m.runs vs_runs, m.outs vs_outs, m.strike_rate vs_sr, m.dots vs_dots, m.evidence
        FROM batter_stats s
        LEFT JOIN batter_phase pp ON pp.player_id = s.player_id AND pp.phase = 'powerplay'
        LEFT JOIN batter_phase md ON md.player_id = s.player_id AND md.phase = 'middle'
        LEFT JOIN batter_phase dt ON dt.player_id = s.player_id AND dt.phase = 'death'
        LEFT JOIN matchups m ON m.batter_id = s.player_id AND m.bowler_id = {a.me}
        WHERE s.tournament_name IS NULL AND s.player_id IN {in_list}
        ORDER BY s.runs DESC""")
    for b in batters:  # average undefined with 0 dismissals
        b["avg_txt"] = fmt(b["average"]) if b["outs"] else f"{int(b['runs'])}* (no dismissals)"
    seen = {r["player_id"] for r in bowlers} | {r["player_id"] for r in batters}
    no_data = q(con, f"SELECT player_id, name FROM players WHERE player_id IN {in_list}")
    no_data = [r for r in no_data if r["player_id"] not in seen]

    me_bat = q(con, "SELECT * FROM batter_stats WHERE player_id = ? AND tournament_name IS NULL", (a.me,))
    me_bowl = q(con, "SELECT * FROM bowler_stats WHERE player_id = ? AND tournament_name IS NULL", (a.me,))

    L = [f"# Opposition report: {team['team_name']} ({season})\n",
         f"Squad: {len(ids)} players listed for this team in {season}. Stats: all league matches in our data, "
         f"career-wide. Me = {me_name} ({a.me}). Head-to-head under {WEAK} balls = weak evidence.\n",
         f"League reference: SR {fmt(lg['sr'])}, economy {fmt(lg['econ'])}, bowler dot% {fmt(lg['dot_pct'])}.\n",
         "## Their bowlers (and me batting against them)\n",
         table(bowlers, [("name", "Bowler", -1), ("innings", "Inns", -1), ("overs", "Overs", -1),
                         ("runs", "Runs", -1), ("wickets", "Wkts", -1), ("economy", "Econ", 1),
                         ("dot_pct", "Dot%", 1), ("strike_rate", "SR (balls/wkt)", 1),
                         ("pp_econ", "PP econ", 1), ("mid_econ", "Mid econ", 1), ("death_econ", "Death econ", 1),
                         ("wides", "Wd", -1), ("noballs", "Nb", -1),
                         ("vs_balls", "Me: balls", -1), ("vs_runs", "Me: runs", -1), ("vs_outs", "Me: outs", -1),
                         ("vs_sr", "Me: SR", 1), ("evidence", "Evidence", -1)]),
         "\n## Their batters (and me bowling to them)\n",
         table(batters, [("name", "Batter", -1), ("innings", "Inns", -1), ("runs", "Runs", -1),
                         ("balls", "Balls", -1), ("avg_txt", "Avg", -1), ("strike_rate", "SR", 1),
                         ("high_score", "HS", -1), ("dot_pct", "Dot%", 1), ("boundary_pct", "Bdry%", 1),
                         ("pp_sr", "PP SR", 1), ("mid_sr", "Mid SR", 1), ("death_sr", "Death SR", 1),
                         ("vs_balls", "vs me: balls", -1), ("vs_runs", "vs me: runs", -1),
                         ("vs_outs", "vs me: outs", -1), ("evidence", "Evidence", -1)]),
         "\n## Squad members with no batting or bowling data\n",
         (", ".join(r["name"] for r in no_data) or "_none_") + "\n",
         "\n## Me (career in our data)\n",
         table(me_bat, [("innings", "Bat inns", -1), ("runs", "Runs", -1), ("balls", "Balls", -1),
                        ("outs", "Outs", -1), ("strike_rate", "SR", 1), ("dot_pct", "Dot%", 1),
                         ("high_score", "HS", -1)]),
         table(me_bowl, [("innings", "Bowl inns", -1), ("overs", "Overs", -1), ("runs", "Runs", -1),
                         ("wickets", "Wkts", -1), ("economy", "Econ", 1), ("dot_pct", "Dot%", 1)])]

    OUT.mkdir(exist_ok=True)
    path = OUT / f"opp_{tid}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {path}  ({len(bowlers)} bowlers, {len(batters)} batters, {len(no_data)} without data)")


if __name__ == "__main__":
    main()
