# HomeworkXI - A Personal Cricket Analyst

A local, LLM-assisted analyst for amateur T20 cricket. It turns ball-by-ball scorecard data into
validated stats, then lets a local model answer questions like *"What are my weaknesses as a batter?"*
or *"Which of their bowlers should I see off?"*. Every number it quotes is checked against the data.

I built it to prepare for matches in my own league, where nobody has analytics beyond the basic
scorecard. Everything runs on a laptop: no paid APIs, no cloud.

## Why it's built this way

The main design question was **where to let the LLM in, and where to keep it out**.

- **The LLM does no parsing and doesn't produce the base stats.** Parsing and stats are deterministic
  Python + SQL (DuckDB). A local 8-14B model misreads data too often to own those numbers.
- **The model handles the analysis.** It chooses which slices to query (phase, bowler type,
  dismissal type, opponent, ...), compares against league baselines, and reads the per-ball rows to
  decide what's going on. That's the part where a model adds something a fixed report can't.
- **Every number is traced.** After the model answers, a checker pulls each number out of the answer
  and looks for it in the tool results. Numbers it can't find are flagged as *model-computed, unverified*
  (flagged, not blocked, because the model is allowed to do arithmetic). An exact `calculate`
  tool is there so it doesn't need to do arithmetic in its head.
- **Validation against ground truth.** The scorecard is the source of truth. Delivery-level data
  is reconciled against it before any stats are trusted.

## Pipeline

```
raw match files ──► parse/ ──► DuckDB ──► stats/ ──► report.py      (deterministic Markdown report)
                    (validate)            (check)  └─► agents/      (LLM analyst over tools)
```

| Stage | What it does |
|---|---|
| `parse/build.py` | Raw scorecard + commentary → `matches`, `innings`, `players`, `batting`, `bowling`, `deliveries`. Attributes each ball to a batter and bowler by fuzzy-matching names against the players who could actually have been involved in that over. Extracts shot and fielding position from commentary using fixed vocabularies, not free-text guessing. |
| `parse/validate.py` | Reconciles deliveries with scorecards: innings runs, extras, wickets, legal balls, per-batter runs/balls/4s/6s, dismissals, per-bowler figures. Hard failures exit non-zero. Known differences in how the source counts things (e.g. a retirement recorded as a ball) are reported as info rather than hidden. |
| `stats/build_stats.py` | Batter/bowler stats per season, by phase (powerplay / middle / death), and batter-vs-bowler matchups. Matchups under 6 balls are marked weak evidence. Duplicate player profiles are merged through an alias table. |
| `stats/check_stats.py` | Invariants: totals match scorecards, seasons sum to career, phases sum to totals, matchups sum to batter totals, matchup dismissals equal bowler wickets. |
| `stats/report.py` | Opposition report for a team: their batters and bowlers, plus my personal matchups against them. |
| `agents/` | Tool-using analyst on a local Ollama model (below). |

### The agent

`agents/tools.py` gives the model five tools, all backed by SQL with typed (Pydantic) arguments:

- `find_player(name)`: fuzzy name → player id (the model never guesses ids)
- `list_seasons()`
- `query(role, player_id, filters, group_by)`: one generic slicing tool rather than a dozen narrow ones
- `get_balls(...)`: the raw deliveries behind a slice
- `calculate(expression)`: safe AST-based arithmetic

`agents/analyst.py` runs the tool loop, then a **self-review pass**: the draft answer goes through
the number checker, any unsupported numbers are sent back to the model, and it gets a few more tool
calls to fix them. Invalid tool arguments come back as short, readable errors so the model can
correct itself. Every run writes a full trace (each step, tool call, result size, timing, tokens/s)
to a log file.

## Scoring rules

Cricket stats are easy to get subtly wrong, so the rules are explicit and enforced in SQL:

- Wides and no-balls aren't legal deliveries, and both count against the bowler. Byes and leg-byes don't.
- A batter's balls faced include no-balls but not wides.
- The bowler isn't credited for run-outs, retirements, obstructing or timed out, but is credited for stumpings (even off a wide) and hit wicket.
- Economy = runs conceded / legal balls × 6. Overs like "3.4" are never treated as a decimal.
- A batting average with 0 dismissals is undefined: we show runs and "not out" instead.
- A run-out of the non-striker is stored separately from the batter on strike.

## Running it

Requires Python 3.10+ and [Ollama](https://ollama.com) with any local model that supports tool calling (set it with `--model`).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy config.example.json config.local.json   # your player id/name, league description (gitignored)

python parse\build.py         # raw/ -> db/cricket.duckdb
python parse\validate.py      # reconcile against scorecards
python stats\build_stats.py
python stats\check_stats.py
python agents\test_tools.py

python stats\report.py --list
python stats\report.py --opponent "<team name>"
python agents\analyst.py "What are my weaknesses as a batter?"
python agents\analyst.py --no-think "..."     # faster on CPU
```

**Data isn't included.** The league data is about real people and stays private, and so does the
collection script and the source-specific reader (`parse/rsc.py`, which provides `load_scorecard`,
`load_commentary`, `load_over_feed` and `load_player_info`). A source-agnostic input format is the
next step (below).

## Limitations

- Amateur scoring is noisy. Shot and fielding position exist only where the scorer recorded them,
  and there's no line/length data at all. The agent is told to say so rather than infer it.
- Sample sizes are small. Ball counts appear next to every figure, and anything under 6 balls
  is treated as an anecdote.
- On CPU a 14B model takes minutes per answer. `--no-think` or a smaller model (`--model`) trades quality for speed.
- The number checker is a heuristic: it matches values within rounding, not meaning. It catches
  invented numbers, not numbers quoted against the wrong slice.

## Roadmap

- A source-agnostic input interface ("scorecard in, structured data out"), with
  [Cricsheet](https://cricsheet.org) as the first public source so others can run it end to end
- A larger eval set covering bowling plans, opposition scouting, and adversarial questions
- Splitting the analyst into scout / matchup / planner agents with structured output and code validation

## Stack

Python · DuckDB · pandas · Pydantic · rapidfuzz · Ollama
