"""Verify every number an agent states came from a tool result (CLAUDE.md validator note).

Rounding is normalised: a stated 7.4 matches a tool value 7.43 (within 0.1 at 1 dp).
Small integers (<= SMALL_INT, e.g. "top 3", "2 things") and season labels are allowed.
"""
import json
import re

SMALL_INT = 10
_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.]*\d)")
_SEASON = re.compile(r"\b20\d\d-\d\d\b")
_ID = re.compile(r"\b\d{6,}\b")  # player / match ids are echoed verbatim; checked as exact strings


def _collect(obj, out: set):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, str):
        for m in _NUM.findall(obj):
            out.add(float(m))
        if "." in obj and re.fullmatch(r"\d+\.\d", obj):  # overs like "22.4"
            out.add(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect(v, out)


def check(answer: str, tool_results: list) -> dict:
    """Return {'ok': bool, 'unsupported': [numbers], 'checked': n}."""
    known: set[float] = set()
    for r in tool_results:
        _collect(r if not isinstance(r, str) else json.loads(r) if r.strip()[:1] in "{[" else r, known)
    text = _SEASON.sub(" ", answer)
    text = re.sub(r"\b\d{1,2}(st|nd|rd|th)\b", " ", text)  # ordinals
    unsupported, checked = [], 0
    for m in _NUM.findall(text):
        v = float(m)
        checked += 1
        if v.is_integer() and 0 <= v <= SMALL_INT:
            continue
        if any(abs(v - k) <= 0.1 + 1e-9 for k in known):
            continue
        if any(abs(v - round(k, 1)) <= 0.1 + 1e-9 or abs(v - round(k)) < 1e-9 for k in known):
            continue
        unsupported.append(m)
    return {"ok": not unsupported, "unsupported": unsupported, "checked": checked}


if __name__ == "__main__":
    tool = [{"rows": [{"balls": 21, "runs": 7, "strike_rate": 33.3, "economy": 8.666, "overs": "3.0"}]}]
    assert check("He made 7 off 21 balls at SR 33.3, economy 8.7.", tool)["ok"]
    assert check("League 2025-26: top 3 issues", tool)["ok"]
    assert not check("He struck at 54.2 against spin.", tool)["ok"]
    assert check("Economy 8.67", tool)["ok"]
    print("check_numbers self-test passed")
