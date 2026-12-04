"""Shot and fielding position from commentary text, when the scorer recorded them.

  "Bowler to Batter, 1 run, Pull Shot to Deep backward square leg"
  "Bowler to Batter, OUT Caught, Caught at Long-on by X"
Only fixed vocabularies are matched (no free-text guessing). Positions are named relative
to the batter, so off/leg side holds for left- and right-handers alike.
"""
import re

SHOTS = [
    "Lofted Shot", "Straight Drive", "Square Drive", "On Drive", "Off Drive", "Drive", "Defence",
    "Late Cut", "Cut Shot", "Upper Cut", "Backfoot Punch", "Punch", "Reverse Sweep", "Slog Sweep",
    "Sweep Shot", "Inside Out", "Step Out", "Flick", "Pull Shot", "Hook Shot", "Leg Glance",
    "Inside Edge", "Outside Edge", "Top Edge", "Helicopter Shot", "Switch Hit", "Dilscoop", "Slash Hard",
]

# position -> (side, depth)
POSITIONS = {
    "deep backward square leg": ("leg", "deep"), "deep square leg": ("leg", "deep"),
    "deep mid wicket": ("leg", "deep"), "cow corner": ("leg", "deep"), "wide long-on": ("leg", "deep"),
    "straight long-on": ("straight", "deep"), "long-on": ("leg", "deep"), "fine leg": ("leg", "deep"),
    "short fine leg": ("leg", "infield"), "backward square leg": ("leg", "infield"),
    "square leg": ("leg", "infield"), "mid wicket": ("leg", "infield"), "short mid on": ("leg", "infield"),
    "mid-on": ("leg", "infield"),
    "deep extra cover": ("off", "deep"), "deep cover point": ("off", "deep"), "deep cover": ("off", "deep"),
    "deep backward point": ("off", "deep"), "deep point": ("off", "deep"), "third man": ("off", "deep"),
    "wide long-off": ("off", "deep"), "straight long-off": ("straight", "deep"), "long-off": ("off", "deep"),
    "short third man": ("off", "infield"), "backward point": ("off", "infield"), "short point": ("off", "infield"),
    "point": ("off", "infield"), "short extra cover": ("off", "infield"), "extra cover": ("off", "infield"),
    "cover": ("off", "infield"), "short mid off": ("off", "infield"), "mid-off": ("off", "infield"),
    "wicket keeper": ("behind", "infield"),
}

_SHOT_RE = re.compile(r"\b(" + "|".join(re.escape(s) for s in SHOTS) + r")\b", re.I)
# longest first so "deep backward square leg" wins over "square leg"
_POS_RE = re.compile(r"\b(?:to|at|from)\s+(" + "|".join(
    re.escape(p) for p in sorted(POSITIONS, key=len, reverse=True)) + r")\b", re.I)
_CANON_SHOT = {s.lower(): s for s in SHOTS}


def parse_shot(text: str) -> dict:
    """-> {shot, field_position, field_side, field_depth}; None where not recorded."""
    out = dict(shot=None, field_position=None, field_side=None, field_depth=None)
    if not text:
        return out
    detail = text.split("\nAI:")[0]                 # drop appended AI summaries
    detail = detail.split(",", 1)[1] if "," in detail else ""   # drop "Bowler to Batter"
    m = _SHOT_RE.search(detail)
    if m:
        out["shot"] = _CANON_SHOT[m.group(1).lower()]
    p = _POS_RE.search(detail)
    if p:
        pos = p.group(1).lower()
        out["field_position"] = pos
        out["field_side"], out["field_depth"] = POSITIONS[pos]
    return out


if __name__ == "__main__":
    cases = {
        "A to B, 1 run, Pull Shot to Deep backward square leg": ("Pull Shot", "deep backward square leg", "leg", "deep"),
        "A to B, FOUR,  to Deep backward square leg": (None, "deep backward square leg", "leg", "deep"),
        "A to B, OUT Caught, Caught at Wide long-on by C": (None, "wide long-on", "leg", "deep"),
        "A to B, OUT Run out, Throw from Long-off by C": (None, "long-off", "off", "deep"),
        "A to B, no run, Defence to Backward Point": ("Defence", "backward point", "off", "infield"),
        "A to B, 1 run": (None, None, None, None),
        "A to B, 2 runs, 42/1. CRR 6.63, projected 133.": (None, None, None, None),
        "Sam Toe to B, SIX, Lofted Shot to Straight long-off": ("Lofted Shot", "straight long-off", "straight", "deep"),
    }
    for text, want in cases.items():
        got = tuple(parse_shot(text).values())
        assert got == want, (text, got, want)
    print("shots self-test passed")
