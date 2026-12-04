"""Agentic cricket analyst on a local Ollama model.

The model plans its own analysis: which slices to query, what to compare, what to drill into.
Data comes from agents/tools.py (deterministic SQL); the model does the analysis and any maths
it needs. check_numbers then lists numbers in the answer that are not in any tool result
(i.e. model-computed) so they are visible as unverified.

  python agents\\analyst.py "What are my weaknesses as a batter?"
  python agents\\analyst.py --no-think --heartbeat 15 "How should I bowl to <player name>?"
  python agents\\analyst.py            (interactive)
Every run logs to out/agent_logs/run_<time>.log: timestamped steps, heartbeat progress
(prompt processing / thinking / writing, tokens and tok/s), each tool call and result,
plus the full thinking text and tool outputs (file only).
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import httpx
import ollama
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from settings import CONFIG, require  # noqa: E402
from check_numbers import check  # noqa: E402
from tools import DISPATCH, TOOL_SPECS, list_seasons  # noqa: E402

ME_ID, ME_NAME = require("me_id"), CONFIG["me_name"] or "the user"
MAX_STEPS = 14
REVIEW_STEPS = 4  # the self-review may query a few gaps before rewriting
NUM_CTX = 16384  # per-ball rows are large; Ollama's default context would silently truncate them
LOG_DIR = Path(__file__).resolve().parent.parent / "out" / "agent_logs"  # out/ is gitignored (private data)

SYSTEM = f"""You are a cricket performance analyst for {ME_NAME} (player_id {ME_ID}), who plays in {CONFIG["league"]}.
 "I", "me", "my" in questions mean player_id {ME_ID}. Seasons in the data: {{seasons}}.

How you work:
- You have tools over ball-by-ball data. Decide yourself what to look at. Explore: get the overall picture,
  compare against a baseline (league-wide: omit player_id), then slice (season, phase, bowler_style,
  bowler_type, bowler_arm, batter_hand, dismissal_type, opponent_team, vs_player, over) and drill into
  whatever stands out. Several queries are normal; one is rarely enough.
- Use find_player to get ids for anyone named. Never guess ids.
- Use get_balls to look at the actual deliveries (what happened on each ball) and judge patterns yourself.
- You do the analysis, including any maths it needs, from the data the tools return. Quote tool numbers
  exactly. For multi-step or error-prone arithmetic (summing many balls, rates), the calculate tool is
  available and exact; use your judgement.
- Respect sample size: always mention balls. Rows with evidence=weak (under 6 balls) are anecdotes: never base a
  weakness, strength or action on them. Say when data is thin.
- Comparisons need evidence: never say "below/above average" or quote a league figure unless you queried that
  baseline (same query, player_id omitted) in this conversation.
- Dismissals are central to weaknesses: when asked about batting weaknesses, query how the player gets out
  (group_by dismissal_type) and say what the pattern is. A tool returning 0 rows means that filter matched
  nothing (often a wrong filter value), not that the player has no record.
- Every number you write must come from the row that matches what you claim (same phase, same bowler type,
  same season). Name the slice next to the number, e.g. "SR 29.4 vs right-arm fast in the powerplay (17 balls)".
- Data: outcomes (runs, dots, boundaries, dismissals), bowler type, phase. Shot and fielding position
  (shot, field_position, field_side off/leg/straight/behind, field_depth infield/deep) exist only where the
  scorer recorded them. Check how many balls actually have them before drawing conclusions, and say so.
  There is no line or length data: do not invent it.

- Overall figures (total dismissals, overall strike rate, a phase's strike rate, dismissals of one type) come
  from 'totals' or 'subtotals', never from adding rows yourself.
- Read each row's evidence and row_note.

Answer format: short, direct, written for the player. Lead with the conclusion. Strengths, weaknesses, then
2-4 concrete cricket actions (what to practise or change in a match), each backed by numbers with their ball
counts. Never mention tools, queries or data fields in the answer."""


class RunLog:
    """Timestamped log to console + out/agent_logs/<time>.log, with a heartbeat thread that reports
    progress while the model is busy (prompt processing, thinking, writing)."""

    def __init__(self, heartbeat: float, verbose: bool):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.path = LOG_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"
        self.f = self.path.open("w", encoding="utf-8")
        self.t0 = time.monotonic()
        self.heartbeat, self.verbose = heartbeat, verbose
        self.lock = threading.Lock()
        self.state = None  # dict for the model call in progress
        self._stop = threading.Event()
        threading.Thread(target=self._beat, daemon=True).start()

    def _stamp(self) -> str:
        s = int(time.monotonic() - self.t0)
        return f"{time.strftime('%H:%M:%S')} +{s // 60:02d}:{s % 60:02d}"

    def __call__(self, msg: str, console: bool = True):
        line = f"[{self._stamp()}] {msg}"
        with self.lock:
            self.f.write(line + "\n"); self.f.flush()
            if console:
                print(line, flush=True)

    def raw(self, text: str):  # full thinking / answer text: file only
        with self.lock:
            self.f.write(text + "\n"); self.f.flush()

    def _beat(self):
        while not self._stop.wait(self.heartbeat):
            st = self.state
            if not st:
                continue
            busy = time.monotonic() - st["start"]
            if st["think_chunks"] + st["text_chunks"] == 0:
                self(f"  step {st['step']}: waiting for first output (model loading or reading the prompt), "
                     f"{busy:.0f}s")
            else:
                n = st["think_chunks"] + st["text_chunks"]
                gen = time.monotonic() - st["first"]
                phase = "writing answer/tool call" if st["text_chunks"] else "thinking"
                tail = (st["text"] or st["thinking"])[-90:].replace("\n", " ")
                self(f"  step {st['step']}: {phase}, ~{n} tokens so far, {n / max(gen, 1e-6):.1f} tok/s, "
                     f"{busy:.0f}s | ...{tail}")

    def close(self):
        self._stop.set()
        self.f.close()


def _chat(log: RunLog, step: int, model: str, messages: list, think: bool, tools: bool):
    """One streamed model call with progress tracking. Returns an assistant message dict."""
    prompt_chars = sum(len(m["content"] if isinstance(m, dict) else (m.content or "")) for m in messages)
    st = dict(step=step, start=time.monotonic(), first=None, think_chunks=0, text_chunks=0,
              thinking="", text="", prompt_chars=prompt_chars)
    log.state = st
    log(f"step {step}: sent {len(messages)} messages (~{prompt_chars // 4} tokens) to {model}"
        f"{' with tools' if tools else ''}, think={think}")
    tool_calls, final = [], None
    stream = ollama.chat(model=model, messages=messages, tools=TOOL_SPECS if tools else None, stream=True,
                         think=think, options={"temperature": 0.2, "num_ctx": NUM_CTX})
    for chunk in stream:
        m = chunk.message
        if st["first"] is None and (m.thinking or m.content or m.tool_calls):
            st["first"] = time.monotonic()
            log(f"step {step}: first output after {st['first'] - st['start']:.0f}s (prompt processed)")
        if m.thinking:
            st["thinking"] += m.thinking; st["think_chunks"] += 1
        if m.content:
            st["text"] += m.content; st["text_chunks"] += 1
        if m.tool_calls:
            tool_calls += m.tool_calls
        if chunk.done:
            final = chunk
    log.state = None
    took = time.monotonic() - st["start"]
    if final is not None and final.eval_count:
        gen_s = (final.eval_duration or 0) / 1e9
        log(f"step {step}: done in {took:.0f}s | prompt {final.prompt_eval_count} tok in "
            f"{(final.prompt_eval_duration or 0) / 1e9:.0f}s | generated {final.eval_count} tok in {gen_s:.0f}s "
            f"({final.eval_count / max(gen_s, 1e-6):.1f} tok/s) | thinking {len(st['thinking'])} chars, "
            f"text {len(st['text'])} chars, tool calls {len(tool_calls)}")
    if st["thinking"]:
        log.raw(f"----- step {step} thinking -----\n{st['thinking']}\n-----")
        if log.verbose:
            print(f"    thinking: {st['thinking'][:600]}{'...' if len(st['thinking']) > 600 else ''}")
    msg = {"role": "assistant", "content": st["text"]}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def _chat_retry(log: RunLog, step: int, model: str, messages: list, think: bool, tools: bool):
    """If the Ollama server drops the connection (e.g. the app restarted), wait for it and retry once."""
    try:
        return _chat(log, step, model, messages, think, tools)
    except (httpx.HTTPError, ConnectionError) as e:
        log.state = None
        log(f"step {step}: connection to Ollama lost ({type(e).__name__}: {e}); waiting for the server")
        for _ in range(60):
            time.sleep(5)
            try:
                ollama.list()
                break
            except Exception:
                continue
        else:
            raise
        log(f"step {step}: server is back, retrying the step (model reloads first)")
        return _chat(log, step, model, messages, think, tools)


REVIEW = """Before this goes to the player, review your draft answer against the tool results above.
Check every claim:
1. Each number: is it in the tool row that matches the slice you attached it to (same phase, bowler type,
   season, group)? If it came from a different row, fix it.
2. Comparisons: any league figure or "above/below average" without a league query in this conversation must be
   removed, or run that query now.
3. Weak evidence: remove any weakness, strength or action resting on rows with evidence=weak.
4. Dismissals: if you queried them, does the answer state the total (from totals) and the pattern? If not, add it.
   If your reasoning found a corrected number, the final answer must use the corrected number.
5. Gaps: if a conclusion needs data you haven't fetched, query it now.
6. The answer must not mention tools, queries or data fields.
{flags}
Then write the final corrected answer only, same format. Do not mention this review."""


def _loop(log: RunLog, model: str, messages: list, think: bool, results: list, first_step: int, max_steps: int):
    """Model <-> tools until the model answers without tool calls (or max_steps). Returns (msg, next_step)."""
    step = first_step
    for step in range(first_step, first_step + max_steps):
        msg = _chat_retry(log, step, model, messages, think, tools=True)
        messages.append(msg)
        if not msg.get("tool_calls"):
            return msg, step + 1
        for call in msg["tool_calls"]:
            name, args = call.function.name, dict(call.function.arguments or {})
            log(f"  tool call: {name}({json.dumps(args, default=str)[:400]})")
            t = time.monotonic()
            try:
                out = DISPATCH[name](**args)
            except ValidationError as e:  # bad arguments: short, plain message so the model can fix them
                out = {"error": "invalid arguments: " + "; ".join(
                    f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors())
                    + ". Fix the arguments and call again."}
            except Exception as e:
                out = {"error": f"{type(e).__name__}: {e}"}
            results.append(out)
            body = json.dumps(out, default=str)
            n = len(out.get("rows", out.get("balls", out.get("candidates", []))) or [])
            log(f"  tool result: {name} -> {n} rows, {len(body)} chars, {time.monotonic() - t:.2f}s"
                f"{' ERROR ' + out['error'] if 'error' in out else ''}")
            log.raw(f"----- {name} result -----\n{body}\n-----")
            messages.append({"role": "tool", "content": body, "tool_name": name})
    log(f"hit the step limit ({max_steps}): asking for an answer with what it has")
    messages.append({"role": "user", "content": "Stop querying. Answer now with what you have."})
    msg = _chat_retry(log, step + 1, model, messages, think, tools=False)
    messages.append(msg)
    return msg, step + 2


def run(question: str, model: str, log: RunLog, think: bool = True, history: list | None = None,
        review: bool = True) -> tuple[str, list]:
    seasons = ", ".join(s["season"] for s in list_seasons()["seasons"])
    messages = history or [{"role": "system", "content": SYSTEM.replace("{seasons}", seasons)}]
    messages.append({"role": "user", "content": question})
    results = []
    log(f"question: {question}")

    msg, step = _loop(log, model, messages, think, results, 1, MAX_STEPS)

    if review:
        draft = msg["content"] or ""
        log.raw(f"----- draft answer -----\n{draft}\n-----")
        v = check(draft, results)
        flags = (f"7. The automatic number check could not find these numbers in any tool result: "
                 f"{', '.join(v['unsupported'])}. Verify or remove each." if not v["ok"] else "")
        log(f"self-review: draft has {v['checked']} numbers, not from tools: {v['unsupported']}; reviewing")
        messages.append({"role": "user", "content": REVIEW.format(flags=flags)})
        msg, step = _loop(log, model, messages, think, results, step, REVIEW_STEPS)

    answer = msg["content"] or ""
    # Advisory: the model may do its own maths, so numbers not found in tool output are
    # reported as model-computed (unverified), not rejected.
    verdict = check(answer, results)
    log(f"number check: {verdict['checked']} numbers, not from tools: {verdict['unsupported']}")
    if not verdict["ok"]:
        answer += f"\n\n[unverified, model-computed numbers: {', '.join(verdict['unsupported'])}]"
    log.raw(f"----- answer -----\n{answer}\n-----")
    log(f"finished: {len(results)} tool calls")
    return answer, messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--model", default="qwen3:14b")
    ap.add_argument("--no-think", action="store_true", help="turn off Qwen3 thinking (much faster on CPU)")
    ap.add_argument("--heartbeat", type=float, default=30, help="seconds between progress lines")
    ap.add_argument("--verbose", action="store_true", help="also print each step's thinking to the console")
    ap.add_argument("--no-review", action="store_true", help="skip the self-review step (faster, less reliable)")
    a = ap.parse_args()
    log = RunLog(a.heartbeat, a.verbose)
    print(f"log file: {log.path}", flush=True)
    try:
        if a.question:
            answer, _ = run(" ".join(a.question), a.model, log, think=not a.no_think, review=not a.no_review)
            print(f"\n{answer}")
            return
        history = None
        while True:
            try:
                q = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q in ("", "exit", "quit"):
                break
            answer, history = run(q, a.model, log, think=not a.no_think, history=history, review=not a.no_review)
            print(f"\nanalyst> {answer}")
    finally:
        log.close()


if __name__ == "__main__":
    main()

