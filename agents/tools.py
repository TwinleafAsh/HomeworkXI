"""Tools the analyst agent calls. Parsing and the base stats are deterministic SQL;
the LLM chooses what to look at, does the analysis, and may do its own maths on what these return.

Tools:
  find_player(name)        fuzzy name -> player_id candidates with their teams per season
  list_seasons()           seasons and teams in the data
  query(...)               generic slice: role, player, filters, group_by -> rows of computed metrics
  get_balls(...)           the per-ball rows behind a slice (what the player actually did)
  calculate(expression)    exact arithmetic for whatever the model decides to compute
"""
from __future__ import annotations

import ast
import operator
from pathlib import Path
from typing import Literal, Optional

import duckdb
from pydantic import BaseModel, Field
from rapidfuzz import fuzz, process

DB = Path(__file__).resolve().parent.parent / "db" / "cricket.duckdb"
WEAK_BALLS = 6

GroupDim = Literal["season", "phase", "bowler_type", "bowler_style", "bowler_arm", "batter_hand",
                   "dismissal_type", "opponent_team", "vs_player", "over", "match", "ground",
                   "shot", "field_position", "field_side", "field_depth"]


class Filters(BaseModel):
    season: Optional[list[str]] = Field(None, description='season names exactly as list_seasons returns them')
    phase: Optional[Literal["powerplay", "middle", "death"]] = None
    bowler_type: Optional[str] = Field(None, description=(
        'a specific style, e.g. "Right-arm Off Break", "Left-arm fast". For pace vs spin use bowler_style.'))
    bowler_style: Optional[Literal["pace", "spin"]] = None
    bowler_arm: Optional[Literal["right-arm", "left-arm"]] = None
    batter_hand: Optional[Literal["RHB", "LHB"]] = None
    opponent_team: Optional[str] = Field(None, description="substring of the opposing team's name")
    vs_player_id: Optional[int] = Field(None, description="the opposing bowler (role=batting) or batter (role=bowling)")
    over_from: Optional[int] = Field(None, description="1-based, inclusive")
    over_to: Optional[int] = Field(None, description="1-based, inclusive")
    match_id: Optional[int] = None
    shot: Optional[str] = Field(None, description='e.g. "Pull Shot", "Lofted Shot"')
    field_side: Optional[Literal["off", "leg", "straight", "behind"]] = None
    field_depth: Optional[Literal["infield", "deep"]] = None
    shot_recorded_only: bool = Field(False, description=(
        "keep only balls where the scorer recorded a shot or fielding position. Not every ball has one; "
        "group_by shot/field without this flag to see how many are 'not recorded'."))


class QueryArgs(BaseModel):
    role: Literal["batting", "bowling"]
    player_id: Optional[int] = Field(None, description="omit for league-wide rows (e.g. league baseline)")
    filters: Filters = Field(default_factory=Filters)
    group_by: list[GroupDim] = Field(default_factory=list, max_length=2, description=(
        "AT MOST 2 dimensions per query. To look at more, run separate queries."))
    min_balls: int = Field(0, description="drop groups with fewer balls (groups containing dismissals are always kept)")
    order_by: Optional[str] = Field(None, description="a metric name, sorted descending")
    limit: int = Field(25, le=100)


# group-by dimension -> SQL expression, per role (opponent side differs)
def _dims(role: str) -> dict[str, str]:
    opp_team = "bowling_team" if role == "batting" else "batting_team"
    return {
        "season": "e.tournament_name",
        "phase": "e.phase",
        "bowler_type": "COALESCE(e.bowling_type, 'unknown')",
        "bowler_style": "COALESCE(e.bowler_style, 'unknown')",
        "bowler_arm": "COALESCE(e.bowler_arm, 'unknown')",
        "batter_hand": "COALESCE(e.batter_hand, 'unknown')",
        # only balls where THIS player was dismissed (batting) / credited (bowling) carry a type;
        # everything else is one bucket, so it can't be misread as "never out"
        "dismissal_type": "e.wicket_type",  # query() restricts dismissal groupings to the dismissal balls
        "opponent_team": f"e.{opp_team}",
        "vs_player": "op.name",
        "over": "e.over + 1",
        "match": "e.match_id::VARCHAR || ' ' || left(e.start_datetime, 10)",
        "ground": "e.ground_name",
        "shot": "COALESCE(e.shot, 'not recorded')",
        "field_position": "COALESCE(e.field_position, 'not recorded')",
        "field_side": "COALESCE(e.field_side, 'not recorded')",
        "field_depth": "COALESCE(e.field_depth, 'not recorded')",
    }


# Events per role. Batting includes dismissals off balls the player did not face
# (non-striker run outs) as zero-ball rows so outs are complete.
_EVENTS = {
    "batting": """
        SELECT dl.*, bat AS player, bowl AS opp,
               batter_faced::INT AS balls, runs_bat AS runs,
               (is_wicket AND out_id = bat)::INT AS outs,
               (is_legal AND runs_bat = 0)::INT AS dots,
               (runs_bat = 1)::INT AS ones, is_four::INT AS fours, is_six::INT AS sixes
        FROM dl
        UNION ALL
        SELECT dl.*, out_id AS player, bowl AS opp, 0, 0, 1, 0, 0, 0, 0
        FROM dl WHERE is_wicket AND out_id IS NOT NULL AND out_id <> bat""",
    "bowling": """
        SELECT dl.*, bowl AS player, bat AS opp,
               is_legal::INT AS balls, bowler_runs AS runs,
               bowler_credited::INT AS outs,
               (is_legal AND bowler_runs = 0)::INT AS dots,
               (runs_bat = 1)::INT AS ones, is_four::INT AS fours, is_six::INT AS sixes
        FROM dl""",
}

_METRICS = {
    "batting": """
        COUNT(DISTINCT (e.match_id, e.inning)) AS innings, SUM(e.balls) AS balls, SUM(e.runs) AS runs,
        SUM(e.outs) AS outs, SUM(e.dots) AS dots, SUM(e.ones) AS singles, SUM(e.fours) AS fours, SUM(e.sixes) AS sixes,
        ROUND(100.0 * SUM(e.runs) / NULLIF(SUM(e.balls), 0), 1) AS strike_rate,
        ROUND(SUM(e.runs) / NULLIF(SUM(e.outs), 0), 1) AS average,
        ROUND(SUM(e.balls) / NULLIF(SUM(e.outs), 0), 1) AS balls_per_dismissal,
        ROUND(100.0 * SUM(e.dots) / NULLIF(SUM(e.balls), 0), 1) AS dot_pct,
        ROUND(100.0 * (SUM(e.fours) + SUM(e.sixes)) / NULLIF(SUM(e.balls), 0), 1) AS boundary_pct""",
    "bowling": """
        COUNT(DISTINCT (e.match_id, e.inning)) AS innings, SUM(e.balls) AS balls,
        (SUM(e.balls) // 6)::VARCHAR || '.' || (SUM(e.balls) % 6)::VARCHAR AS overs,
        SUM(e.runs) AS runs_conceded, SUM(e.outs) AS wickets, SUM(e.dots) AS dots,
        SUM(e.fours) AS fours_conceded, SUM(e.sixes) AS sixes_conceded,
        SUM((e.extra_type LIKE 'WD%')::INT) AS wides, SUM((e.extra_type LIKE 'NB%')::INT) AS noballs,
        ROUND(6.0 * SUM(e.runs) / NULLIF(SUM(e.balls), 0), 1) AS economy,
        ROUND(SUM(e.runs) / NULLIF(SUM(e.outs), 0), 1) AS average,
        ROUND(SUM(e.balls) / NULLIF(SUM(e.outs), 0), 1) AS balls_per_wicket,
        ROUND(100.0 * SUM(e.dots) / NULLIF(SUM(e.balls), 0), 1) AS dot_pct""",
}


def _con():
    return duckdb.connect(str(DB), read_only=True)


def _records(df):
    df = df.astype(object).where(df.notna(), None)
    rows = df.to_dict("records")
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float) and v.is_integer() and k not in ("strike_rate", "average", "economy", "dot_pct",
                                                                      "boundary_pct", "balls_per_dismissal",
                                                                      "balls_per_wicket"):
                r[k] = int(v)
    return rows


def _bowler_types() -> list[str]:
    with _con() as con:
        return [r[0] for r in con.execute(
            "SELECT DISTINCT bowling_type FROM players WHERE bowling_type IS NOT NULL ORDER BY 1").fetchall()]


def _where(a) -> tuple[list[str], list]:
    """WHERE clauses + params for role/player/filters, shared by query and get_balls."""
    f = a.filters
    if f.bowler_type is not None:  # free text: validate so a wrong value errors instead of silently matching 0 rows
        known = {t.lower(): t for t in _bowler_types()}
        if f.bowler_type.lower() not in known:
            raise ValueError(f"unknown bowler_type {f.bowler_type!r}. Valid values: {sorted(known.values())}. "
                             "For pace vs spin use bowler_style ('pace' or 'spin') instead.")
        f = f.model_copy(update={"bowler_type": known[f.bowler_type.lower()]})
    where, params = ["1=1"], []
    if a.player_id is not None:
        where.append("e.player = ?"); params.append(a.player_id)
    if f.season:
        where.append(f"e.tournament_name IN ({','.join('?' * len(f.season))})"); params += f.season
    for col, val in (("phase", f.phase), ("bowling_type", f.bowler_type), ("bowler_style", f.bowler_style),
                     ("bowler_arm", f.bowler_arm), ("batter_hand", f.batter_hand), ("match_id", f.match_id),
                     ("shot", f.shot), ("field_side", f.field_side), ("field_depth", f.field_depth)):
        if val is not None:
            where.append(f"e.{col} = ?"); params.append(val)
    if f.opponent_team:
        col = "bowling_team" if a.role == "batting" else "batting_team"
        where.append(f"lower(e.{col}) LIKE ?"); params.append(f"%{f.opponent_team.lower()}%")
    if f.vs_player_id is not None:
        where.append("e.opp = ?"); params.append(f.vs_player_id)
    if f.shot_recorded_only:
        where.append("(e.shot IS NOT NULL OR e.field_position IS NOT NULL)")
    if f.over_from is not None:
        where.append("e.over + 1 >= ?"); params.append(f.over_from)
    if f.over_to is not None:
        where.append("e.over + 1 <= ?"); params.append(f.over_to)
    return where, params


def query(args: QueryArgs | dict) -> dict:
    a = args if isinstance(args, QueryArgs) else QueryArgs.model_validate(args)
    dims = _dims(a.role)
    where, params = _where(a)
    by_dismissal = "dismissal_type" in a.group_by
    if by_dismissal:
        # Only the dismissal balls themselves. Ball-based rates on them are meaningless (every wicket ball is a
        # "dot"), and the rest of the balls belong in totals/subtotals, not in a misleading leftover bucket.
        where.append("e.outs > 0")

    sel = [f"{dims[g]} AS {g}" for g in a.group_by]
    if "vs_player" in a.group_by:
        sel.append("e.opp AS vs_player_id")
    group = ", ".join(sel)
    metric_cols = {"batting": ["innings", "balls", "runs", "outs", "dots", "singles", "fours", "sixes", "strike_rate",
                               "average", "balls_per_dismissal", "dot_pct", "boundary_pct"],
                   "bowling": ["innings", "balls", "runs_conceded", "wickets", "dots", "fours_conceded",
                               "sixes_conceded", "wides", "noballs", "economy", "average", "balls_per_wicket",
                               "dot_pct"]}[a.role]
    order = a.order_by if a.order_by in metric_cols else "balls"
    sql = f"""
        WITH e AS ({_EVENTS[a.role]})
        SELECT {group + ',' if group else ''} {_METRICS[a.role]}
        FROM e LEFT JOIN players op ON op.player_id = e.opp
        WHERE {' AND '.join(where)}
        {'GROUP BY ' + ', '.join(str(i + 1) for i in range(len(sel))) if sel else ''}
        HAVING SUM(e.balls) >= ? OR SUM(e.outs) > 0   -- min_balls never hides dismissals
        ORDER BY {order} DESC NULLS LAST
        LIMIT {int(a.limit)}"""
    params.append(a.min_balls)
    with _con() as con:
        rows = _records(con.execute(sql, params).df())
    outs_key = "outs" if a.role == "batting" else "wickets"
    if by_dismissal:
        # dismissal rows carry counts only: judge them by how many dismissals, not balls
        keep = [g for g in a.group_by] + (["vs_player_id"] if "vs_player" in a.group_by else [])
        rows = [{**{k: r[k] for k in keep}, "dismissals": r[outs_key], "innings": r["innings"],
                 "evidence": "ok" if r[outs_key] >= 2 else "weak"} for r in rows]
        rows.sort(key=lambda r: -r["dismissals"])
    else:
        for r in rows:
            r["evidence"] = "weak" if (r.get("balls") or 0) < WEAK_BALLS else "ok"
    result = {"query": a.model_dump(exclude_none=True), "rows": rows,
              "note": (f"evidence=weak means under {WEAK_BALLS} balls (dismissal rows: fewer than 2 dismissals). "
                       "average/economy null = no dismissals or no balls."
                       + (" Dismissal rows hold dismissal counts only; batting/bowling figures are in totals and "
                          "subtotals." if by_dismissal else ""))}
    if a.group_by:
        # same filters, no grouping: the real overall figures, so nothing needs adding up across rows
        tot = query(a.model_copy(update={"group_by": [], "min_balls": 0, "order_by": None}))["rows"]
        result["totals"] = tot[0] if tot else None
    if len(a.group_by) == 2:
        # each dimension on its own, e.g. dismissals by type overall and figures per phase: no mental sums
        result["subtotals"] = {g: query(a.model_copy(update={"group_by": [g], "order_by": None}))["rows"]
                               for g in a.group_by}
    return result


class BallsArgs(BaseModel):
    role: Literal["batting", "bowling"]
    player_id: int
    filters: Filters = Field(default_factory=Filters)
    wickets_only: bool = Field(False, description="only balls where the player was dismissed (batting) or took a wicket (bowling)")
    limit: int = Field(60, le=150, description="most recent balls first")


def get_balls(args: BallsArgs | dict) -> dict:
    """The actual deliveries behind a slice, one row per ball, most recent first."""
    a = args if isinstance(args, BallsArgs) else BallsArgs.model_validate(args)
    where, params = _where(a)
    if a.wickets_only:
        where.append("e.outs > 0")
    sql = f"""
        WITH e AS ({_EVENTS[a.role]})
        SELECT e.tournament_name AS season, left(e.start_datetime, 10) AS date, e.match_id,
               e.over + 1 AS over, e.ball_in_over AS ball, e.phase,
               {'op.name AS bowler, e.bowling_type AS bowler_type' if a.role == 'batting'
                else 'op.name AS batter, e.batter_hand'},
               e.runs_bat, e.extra_type, e.extra_runs, e.balls AS counts_as_ball,
               CASE WHEN e.outs > 0 THEN e.wicket_type END AS wicket,
               e.shot, e.field_position, e.field_side, e.field_depth,
               split_part(e.commentary, chr(10) || 'AI:', 1) AS commentary
        FROM e LEFT JOIN players op ON op.player_id = e.opp
        WHERE {' AND '.join(where)}
        ORDER BY e.start_datetime DESC, e.match_id DESC, e.inning DESC, e.seq DESC
        LIMIT {int(a.limit)}"""
    with _con() as con:
        rows = _records(con.execute(sql, params).df())
        total = con.execute(f"WITH e AS ({_EVENTS[a.role]}) SELECT COUNT(*) FROM e "
                            f"WHERE {' AND '.join(where)}", params).fetchone()[0]
    return {"query": a.model_dump(exclude_none=True), "returned": len(rows), "matching_rows": total,
            "balls": rows,
            "note": "returned may be fewer than matching_rows (limit). query gives exact totals for the whole slice."}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculate(expression: str) -> dict:
    """Exact arithmetic for an expression the model writes: numbers, + - * /, parentheses, round()."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "round" and 1 <= len(n.args) <= 2:
            return round(*[ev(x) for x in n.args])
        raise ValueError("only numbers, + - * /, parentheses and round() are allowed")
    try:
        value = ev(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        return {"expression": expression, "error": "division by zero"}
    except (SyntaxError, ValueError) as e:
        return {"expression": expression, "error": str(e)}
    return {"expression": expression, "result": round(value, 2) if isinstance(value, float) else value}


def find_player(name: str, limit: int = 5) -> dict:
    with _con() as con:
        players = _records(con.execute("SELECT player_id, name, aliases, bowling_type, batting_hand FROM players").df())
        keys = {p["player_id"]: f"{p['name']} | {p['aliases']}".lower() for p in players}
        hits = process.extract(name.lower(), keys, scorer=fuzz.WRatio, limit=limit)
        out = []
        for _, score, pid in hits:
            p = next(x for x in players if x["player_id"] == pid)
            teams = _records(con.execute(
                "SELECT tournament_name AS season, team_name, COUNT(DISTINCT match_id) AS matches "
                "FROM player_teams WHERE player_id = ? GROUP BY ALL ORDER BY season", [pid]).df())
            out.append({**p, "match_score": round(score), "teams": teams})
    return {"candidates": out}


def list_seasons() -> dict:
    with _con() as con:
        return {"seasons": _records(con.execute(
            "SELECT tournament_name AS season, COUNT(DISTINCT match_id) AS matches, "
            "list(DISTINCT team_name ORDER BY team_name) AS teams FROM player_teams GROUP BY 1 ORDER BY 1").df())}


def _inline_schema(model) -> dict:
    """Pydantic schema with $refs inlined and anyOf-null collapsed: easier for small local models."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(o):
        if isinstance(o, dict):
            if "$ref" in o:
                return walk(defs[o["$ref"].split("/")[-1]])
            if "anyOf" in o:
                opts = [x for x in o["anyOf"] if x.get("type") != "null"]
                if len(opts) == 1:
                    merged = {**{k: v for k, v in o.items() if k != "anyOf"}, **opts[0]}
                    return walk(merged)
            return {k: walk(v) for k, v in o.items() if k not in ("title",)}
        if isinstance(o, list):
            return [walk(x) for x in o]
        return o
    return walk(schema)


# JSON schemas for the LLM's tool calling
TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "find_player", "description": "Find a player's id by (partial) name. Returns candidates with teams per season.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "list_seasons", "description": "Seasons in the data, with match counts and team names.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "query",
        "description": ("Compute batting or bowling stats for a slice of ball-by-ball data. Pick role, player, "
                        "filters and up to 2 group_by dimensions. Returns rows with counts and rates already "
                        "computed. Omit player_id for league-wide baselines. Use group_by to compare "
                        "(e.g. season, phase, bowler_style, dismissal_type, vs_player). Grouped results also "
                        "include 'totals' (overall figures for the same filters), and 2-dimension queries "
                        "include 'subtotals' (each dimension on its own). Use those instead of adding rows. "
                        "Grouping by dismissal_type returns dismissal counts only."),
        "parameters": _inline_schema(QueryArgs)}},
    {"type": "function", "function": {
        "name": "get_balls",
        "description": ("The actual deliveries behind a slice: one row per ball with bowler/batter, bowler type, "
                        "runs, extras, dismissal, shot, fielding position and the commentary line. Use it to see "
                        "what the player actually did, e.g. how each dismissal happened or where runs went. "
                        "Same filters as query."),
        "parameters": _inline_schema(BallsArgs)}},
    {"type": "function", "function": {
        "name": "calculate",
        "description": ("Exact arithmetic helper for numbers from other tools, for when precision matters. "
                        "Numbers, + - * /, parentheses, round(). Example: '7 / 9 * 100'."),
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                       "required": ["expression"]}}},
]

DISPATCH = {"find_player": lambda **k: find_player(**k),
            "list_seasons": lambda **k: list_seasons(),
            "query": lambda **k: query(k),
            "get_balls": lambda **k: get_balls(k),
            "calculate": lambda **k: calculate(**k)}
