"""S2: checkpoint positions along a reasoning trace (design doc §9.2).

A checkpoint at position `pos` means "the reasoning is cut after the first `pos` CoT tokens".
Input is the list of per-token decoded strings, so this module needs no tokenizer and is unit-testable.
"""
import re

MARKERS = ["But wait", "Wait", "wait", "Hmm", "Alternatively", "Actually"]
WAIT_MARKERS = {"But wait", "Wait", "wait"}  # S2F counts every "wait", case-insensitive


def token_char_starts(pieces):
    starts, n = [], 0
    for p in pieces:
        starts.append(n)
        n += len(p)
    return starts, n


def _token_at(starts, char_idx):
    """Index of the token that contains character `char_idx`."""
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if starts[mid] <= char_idx:
            lo = mid
        else:
            hi = mid - 1
    return lo


def find_checkpoints(pieces, fixed_interval=128, budgets=(128, 256, 512, 1024, 2048, 4096),
                     max_ckpts=64, seed=0):
    text = "".join(pieces)
    starts, _ = token_char_starts(pieces)
    n = len(pieces)
    found = {}  # pos -> set(types)

    def add(pos, typ):
        if 0 < pos < n:
            found.setdefault(pos, set()).add(typ)

    # markers: cut before the token holding the marker's first character
    marker_re = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(m) for m in MARKERS) + r")(?![A-Za-z])")
    wait_positions = []
    for m in marker_re.finditer(text):
        word = m.group(1)
        pos = _token_at(starts, m.start())
        add(pos, f"marker:{word}")
        if word in WAIT_MARKERS:
            wait_positions.append(pos)
    # paragraph breaks: cut after the token that completes "\n\n"
    for m in re.finditer(r"\n\n", text):
        add(_token_at(starts, m.end() - 1) + 1, "para")
    for pos in range(fixed_interval, n, fixed_interval):
        add(pos, "fixed128")
    for b in budgets:
        add(b, f"budget{b}")

    ckpts = [{"pos": 0, "types": ["t0"]}]
    for pos in sorted(found):
        ckpts.append({"pos": pos, "types": sorted(found[pos])})
    ckpts.append({"pos": n, "types": ["end"]})

    subsampled = False
    if len(ckpts) > max_ckpts:
        subsampled = True
        keep_always = [c for c in ckpts
                       if any(t in ("t0", "end") or t.startswith("marker") or t.startswith("budget") for t in c["types"])]
        rest = [c for c in ckpts if c not in keep_always]
        room = max(0, max_ckpts - len(keep_always))
        if room and rest:
            step = len(rest) / room
            rest = [rest[int(i * step)] for i in range(room)]
        else:
            rest = []
        ckpts = sorted(keep_always + rest, key=lambda c: c["pos"])

    # S2F bookkeeping: k-th "wait" occurrence (1-based) at this checkpoint, using all occurrences
    wait_rank = {}
    for i, p in enumerate(wait_positions, 1):
        wait_rank.setdefault(p, i)
    for c in ckpts:
        c["wait_rank"] = wait_rank.get(c["pos"])
    return ckpts, subsampled
