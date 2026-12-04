"""Parse raw scraped matches into tables in db/cricket.duckdb.

Tables: matches, innings, players, squads, batting, bowling, deliveries.
Deterministic only. Run:  python parse\\build.py
Then validate:            python parse\\validate.py
"""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import pandas as pd
from rapidfuzz import fuzz, process

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from settings import CONFIG  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:  # source-specific reader for raw files; private, not in the public repo
    from rsc import load_commentary, load_over_feed, load_player_info, load_scorecard  # noqa: E402
except ImportError:
    raise SystemExit("parse/rsc.py (the reader for your data source's raw files) is missing. "
                     "It provides load_scorecard, load_commentary, load_over_feed, load_player_info.")
from shots import parse_shot  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
DB = ROOT / "db" / "cricket.duckdb"

# Dismissals the bowler is NOT credited with (CLAUDE.md scoring rules).
NON_BOWLER = ("run out", "retired", "obstruct", "timed out", "handled", "absent", "mankad")
# Season labels to fix where the source named a season inconsistently: {tournament_id: label}, from config.
SEASON_LABELS = CONFIG["season_labels"]
# Events that are not a team wicket at all.
NOT_WICKET = ("retired hurt", "absent hurt")


def norm_name(name: str) -> str:
    """Display name -> comparison key: drop (c)/(wk)/†/*, case, extra spaces."""
    n = re.sub(r"\((c|wk|c\s*&\s*wk|vc)\)", " ", name, flags=re.I)
    n = n.replace("†", " ").replace("*", " ")
    return re.sub(r"\s+", " ", n).strip().lower()


def overs_to_balls(overs) -> int:
    """'3.4' or 3.4 or 4 -> legal balls. Never treat overs as a decimal."""
    s = str(overs)
    whole, _, part = s.partition(".")
    return int(whole or 0) * 6 + int(part or 0)


def compact(key: str) -> str:
    """'k v' / 'k.v' -> 'kv' for a second, spacing-insensitive match."""
    return re.sub(r"[\s.]", "", key)


class NameMap:
    """Maps names seen in commentary to player_ids using the same match's scorecard.

    `primary` holds the players who actually batted/bowled in this innings; the squad
    is a fallback. Two profiles with the same display name in one squad happen
    (duplicate player accounts), so primary must win.
    """

    def __init__(self, fallback: "NameMap | None" = None):
        self.by_key: dict[str, set[int]] = defaultdict(set)
        self.fallback = fallback

    def add(self, name: str, pid: int):
        if pid:
            self.by_key[norm_name(name)].add(int(pid))

    def _match(self, key: str):
        ids = self.by_key.get(key)
        if not ids:
            ids = set().union(*[v for k, v in self.by_key.items() if compact(k) == compact(key)] or [set()])
        if not ids:  # "Manik Madan" vs scorecard "Manik Madan Blk": one name's words within the other's
            words = set(key.split())
            ids = set().union(*[v for k, v in self.by_key.items()
                                if words and (words <= set(k.split()) or set(k.split()) <= words)] or [set()])
            if len(ids) == 1:
                return next(iter(ids)), "subset"
        if len(ids) == 1:
            return next(iter(ids)), "exact"
        return None, ("ambiguous" if ids else "missing")

    def lookup(self, name: str):
        """Return (player_id or None, how) ; how in exact / fuzzy / ambiguous / missing."""
        key = norm_name(name)
        pid, how = self._match(key)
        if how in ("exact", "subset"):
            return pid, how
        if self.fallback is not None:
            fpid, fhow = self.fallback.lookup(name)
            if fhow != "missing" or how == "missing":
                return fpid, fhow
        if how == "ambiguous" or not self.by_key:
            return None, how
        best = process.extractOne(key, list(self.by_key), scorer=fuzz.ratio)
        if best and best[1] >= 85 and len(self.by_key[best[0]]) == 1:
            return next(iter(self.by_key[best[0]])), "fuzzy"
        return None, "missing"


def over_context(feed: list[dict], id_names: dict[int, str]) -> dict:
    """ball_id -> (bowler_id, bowler_name, NameMap of that over's possible batters).

    Uses ids from the per-over summaries, so same-name players are told apart by id:
    bowler = bowler1_id of the over; batter is one of the pair at the end of this over,
    the pair at the end of the previous one (= who started this over), or anyone out in it.
    Overs without a summary (an unfinished last over) are absent: caller falls back to names.
    """
    overs = {}
    for o in feed:
        s = o.get("match_over_summary") or {}
        if s.get("bowler1_id"):
            overs[int(s["over"])] = (s, o.get("match_over_balls") or [])

    def pair(s):
        return {int(s[k + "_id"]): s[k + "_name"] for k in ("batsman1", "batsman2") if s.get(k + "_id")}

    ctx = {}
    for n, (s, balls) in overs.items():
        cands = pair(s) | pair(overs.get(n - 1, ({},))[0])
        for b in balls:
            pid = int(b.get("dismiss_player_id") or 0)
            if b.get("is_out") and pid in id_names:
                cands.setdefault(pid, id_names[pid])
        batters = NameMap()
        for pid, nm in cands.items():
            batters.add(nm, pid)
        for b in balls:
            ctx[b.get("ball_id")] = (int(s["bowler1_id"]), s["bowler1_name"], batters)
    return ctx


def split_bowler_batter(text: str, bowlers: NameMap, batters: NameMap):
    """'Bowler to Batter, FOUR' -> (bowler_name, batter_name). Names may contain ' to '."""
    head = text.split(",", 1)[0]
    cuts = [m.start() for m in re.finditer(r" to ", head)]
    if not cuts:
        return None, None
    for c in cuts:  # prefer the split where both sides resolve exactly
        bw, bt = head[:c], head[c + 4:]
        if bowlers.lookup(bw)[1] == "exact" and batters.lookup(bt)[1] == "exact":
            return bw, bt
    return head[:cuts[0]], head[cuts[0] + 4:]


def delivery_row(b: dict) -> dict:
    """Score one commentary entry under the CLAUDE.md scoring rules."""
    code = (b.get("extra_type_code") or "").upper()
    run, xr = int(b.get("run") or 0), int(b.get("extra_run") or 0)
    dtype = (b.get("dismiss_type") or "").strip()
    dl = dtype.lower()
    is_out = bool(b.get("is_out"))

    wide = code.startswith("WD")
    noball = code.startswith("NB")
    bye_part = code in ("B", "LB") or code.startswith("NB-")  # byes/leg-byes off a legal ball or a no-ball

    # The source's extra_run excludes the 1-run wide/no-ball penalty (validated vs scorecard).
    if wide:
        extras = 1 + xr                # penalty + runs run/boundary off the wide
        conceded = 1 + xr
    elif noball:
        extras = 1 + xr                # penalty + any byes/leg-byes off the no-ball
        conceded = 1 + run             # penalty + off the bat; byes/leg-byes not on bowler
    elif bye_part:
        extras = xr
        conceded = 0
    else:
        extras = xr                    # normally 0; kept so totals still reconcile if not
        conceded = run + xr

    # Retirements and Mankads (non-striker run out before delivery) are events, not balls bowled.
    event_only = dl.startswith(("retired", "mankad"))
    is_ball = not (event_only and run == 0 and xr == 0 and code == "")
    legal = is_ball and not wide and not noball
    is_wicket = is_out and not any(dl.startswith(x) for x in NOT_WICKET)
    credited = is_wicket and not any(x in dl for x in NON_BOWLER)
    if code.startswith("NB-"):
        extra_type = "NB+" + code[3:]
    else:
        extra_type = code or None
    return dict(
        runs_bat=run,
        extra_type=extra_type,
        extra_runs=extras,
        bye_runs=xr if bye_part else 0,
        bowler_runs=conceded,
        is_ball=is_ball,
        is_legal=legal,
        batter_faced=is_ball and not wide,
        is_four=bool(b.get("is_boundry")) and run == 4,   # API spells it "is_boundry"
        is_six=bool(b.get("is_boundry")) and run == 6,
        is_wicket=is_wicket,
        is_retired_hurt=is_out and not is_wicket,
        wicket_type=dtype if is_out else None,
        bowler_credited=credited,
        player_out_id=(int(b.get("dismiss_player_id") or 0) or None) if is_out else None,
    )


def parse_match(mdir: Path, out: dict, issues: list):
    mid = int(mdir.name.split("_")[1])
    holder = load_scorecard(mdir)
    mini = holder.get("miniScoreCardData") or {}
    cards = holder["scoreCardData"]
    team_ids = sorted({int(c["team_id"]) for c in cards})
    team_names = {int(c["team_id"]): c.get("teamName") for c in cards}

    out["matches"].append(dict(
        match_id=mid,
        tournament_id=int(mini.get("tournament_id") or 0) or None,
        tournament_name=SEASON_LABELS.get(str(mini.get("tournament_id")), mini.get("tournament_name")),
        tournament_raw_name=mini.get("tournament_name"),
        round_name=mini.get("tournament_round_name"),
        start_datetime=mini.get("start_datetime"),
        ground_name=mini.get("ground_name"),
        overs=mini.get("overs"),
        ball_type=mini.get("ball_type"),
        toss=mini.get("toss_details"),
        result=mini.get("match_result"),
        winning_team=mini.get("winning_team"),
        win_by=mini.get("win_by"),
        team1_id=team_ids[0] if team_ids else None,
        team2_id=team_ids[1] if len(team_ids) > 1 else None,
    ))

    # Squad per team across both innings: batting lists, yet-to-bat, bowling lists.
    squad: dict[int, NameMap] = defaultdict(NameMap)
    for c in cards:
        bat_team = int(c["team_id"])
        bowl_team = next((t for t in team_ids if t != bat_team), None)
        for src, team, plist in (("batted", bat_team, c.get("batting")),
                                 ("did_not_bat", bat_team, c.get("to_be_bat")),
                                 ("bowled", bowl_team, c.get("bowling"))):
            for p in plist or []:
                if team is None:
                    continue
                squad[team].add(p["name"], p["player_id"])
                out["names"].append((int(p["player_id"]), p["name"]))
                out["squads"].append(dict(match_id=mid, team_id=team, player_id=int(p["player_id"]), source=src))

    for c in cards:
        inn = c["inning"]
        n, bat_team = int(inn["inning"]), int(c["team_id"])
        bowl_team = next((t for t in team_ids if t != bat_team), None)
        # Limited-overs: innings 3+ are super overs. Kept in the tables, excluded from player stats.
        super_over = n > 2 and "limited" in str(mini.get("match_type", "limited")).lower()
        out["innings"].append(dict(
            match_id=mid, inning=n, is_super_over=super_over, team_id=bat_team, team_name=team_names.get(bat_team),
            bowling_team_id=bowl_team, total_run=inn.get("total_run"), total_wicket=inn.get("total_wicket"),
            total_extra=inn.get("total_extra"), overs_played=str(inn.get("overs_played")),
            legal_balls=overs_to_balls(inn.get("overs_played") or 0), is_allout=inn.get("is_allout"),
            penalty_run=inn.get("penalty_run") or 0, extras_summary=(c.get("extras") or {}).get("summary"),
        ))
        for pos, p in enumerate(c.get("batting") or [], 1):
            how = (p.get("how_to_out") or "").strip()
            out["batting"].append(dict(
                match_id=mid, inning=n, team_id=bat_team, player_id=int(p["player_id"]), position=pos,
                name=p["name"], runs=p.get("runs"), balls=p.get("balls"), fours=p.get("4s"), sixes=p.get("6s"),
                minutes=p.get("minutes"), how_out=how, batting_hand=p.get("batting_hand"),
                is_out=bool(how) and not how.lower().startswith(("not out", "retired hurt")),
            ))
        for p in c.get("bowling") or []:
            out["bowling"].append(dict(
                match_id=mid, inning=n, team_id=bowl_team, player_id=int(p["player_id"]), name=p["name"],
                overs=str(p.get("overs")), legal_balls=overs_to_balls(p.get("overs") or 0), maidens=p.get("maidens"),
                runs=p.get("runs"), wickets=p.get("wickets"), dots=p.get("0s"), fours=p.get("4s"),
                sixes=p.get("6s"), wides=p.get("wide"), noballs=p.get("noball"),
            ))

        cfile = mdir / f"commentary_{n}.txt"
        if not cfile.exists():
            issues.append((mid, n, "no commentary file"))
            continue
        # Bowlers for this innings: that innings' bowling list first, then rest of fielding squad.
        bowlers = NameMap(fallback=squad[bowl_team] if bowl_team is not None else None)
        for p in c.get("bowling") or []:
            bowlers.add(p["name"], p["player_id"])
        batters = NameMap(fallback=squad[bat_team])
        for p in c.get("batting") or []:
            batters.add(p["name"], p["player_id"])

        bat_names = {int(p["player_id"]): p["name"]
                     for p in (c.get("batting") or []) + (c.get("to_be_bat") or [])}
        ctx_by_ball = over_context(load_over_feed(cfile), bat_names)
        for info in load_player_info(cfile):
            if info.get("bowling_type"):
                out["styles"].append((int(info["player_id"]), info["bowling_type"].strip()))

        balls = list(reversed(load_commentary(cfile)))  # API returns newest first
        for seq, b in enumerate(balls, 1):
            text = b.get("commentary") or ""
            ctx = ctx_by_ball.get(b.get("ball_id"))
            if ctx and text.startswith(ctx[1] + " to "):
                # Preferred: ids from the over summary; names only pick among this over's batters.
                bw_id, bw_name, bw_how = ctx[0], ctx[1], "id"
                bt_name = text[len(ctx[1]) + 4:].split(",", 1)[0]
                bt_id, bt_how = ctx[2].lookup(bt_name)
                if bt_how == "missing":  # summary can hold a stale batter (scorer fixed it later)
                    bt_id, bt_how = batters.lookup(bt_name)
            else:
                bw_name, bt_name = split_bowler_batter(text, bowlers, batters)
                bw_id, bw_how = bowlers.lookup(bw_name) if bw_name else (None, "missing")
                bt_id, bt_how = batters.lookup(bt_name) if bt_name else (None, "missing")
            for role, nm, how in (("bowler", bw_name, bw_how), ("batter", bt_name, bt_how)):
                if how not in ("exact", "id", "subset"):
                    issues.append((mid, n, f"{role} name {how}: {nm!r} @ {b.get('ball')}"))
            label = str(b.get("ball"))
            whole, _, part = label.partition(".")
            row = dict(
                match_id=mid, inning=n, is_super_over=super_over, seq=seq, ball_id=b.get("ball_id"), ball_label=label,
                over=int(b.get("current_over") or 0) - 1,  # 0-based over
                ball_in_over=int(part) if part not in ("", "0") else 6,
                batting_team_id=bat_team, bowling_team_id=bowl_team,
                bowler_id=bw_id, batter_id=bt_id, bowler_name=bw_name, batter_name=bt_name,
                commentary=b.get("commentary"),
            )
            row.update(delivery_row(b))
            row.update(parse_shot(text))
            out["deliveries"].append(row)


def main():
    out = defaultdict(list)
    issues: list = []
    mdirs = sorted(p for p in RAW.glob("match_*") if p.is_dir() and (p / "done").exists())
    for mdir in mdirs:
        try:
            parse_match(mdir, out, issues)
        except Exception as e:  # keep going; report at the end
            issues.append((mdir.name, None, f"PARSE ERROR {type(e).__name__}: {e}"))

    # players: most frequent display name per id (cleaned)
    names = defaultdict(Counter)
    for pid, nm in out.pop("names"):
        names[pid][re.sub(r"\s+", " ", re.sub(r"\((c|wk|c\s*&\s*wk|vc)\)|†|\*", " ", nm, flags=re.I)).strip()] += 1
    styles = defaultdict(Counter)
    for pid, st in out.pop("styles", []):
        styles[pid][st] += 1
    hands = defaultdict(Counter)
    for r in out["batting"]:
        if r.get("batting_hand"):
            hands[r["player_id"]][r["batting_hand"]] += 1
    out["players"] = [dict(player_id=pid, name=c.most_common(1)[0][0],
                           aliases="; ".join(sorted(c)),
                           bowling_type=styles[pid].most_common(1)[0][0] if styles[pid] else None,
                           batting_hand=hands[pid].most_common(1)[0][0] if hands[pid] else None)
                      for pid, c in names.items()]

    DB.parent.mkdir(exist_ok=True)
    con = duckdb.connect(str(DB))
    out["squads"] = list({(r["match_id"], r["team_id"], r["player_id"], r["source"]): r
                          for r in out["squads"]}.values())
    for table in ("matches", "innings", "players", "squads", "batting", "bowling", "deliveries"):
        df = pd.DataFrame(out[table])
        con.register("df", df)
        con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM df")
        con.unregister("df")
        print(f"{table:11s} {len(df):6d} rows")
    issues_df = pd.DataFrame(issues, columns=["match_id", "inning", "issue"]).astype(str)
    con.register("df", issues_df)
    con.execute("CREATE OR REPLACE TABLE parse_issues AS SELECT * FROM df")
    con.close()

    print(f"\n{len(mdirs)} matches parsed into {DB}")
    print(f"{len(issues)} parse issues")
    for i in issues[:40]:
        print("  ", i)


if __name__ == "__main__":
    main()
