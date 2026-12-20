"""S5: offline stopping policies on logged trajectories (design doc §4.4, §4.7, §6.1, §6.2).

An item for this module is a dict:
  id, benchmark, coarse_type, answer (gold letter),
  ckpts: list sorted by pos; ckpts[0] is t0 (pos 0), ckpts[-1] has 'end' in types. Each ckpt has
         pos, types, wait_rank, piV (letter -> prob, normalized readout with video).
  E: letter -> first-look evidence log(piV0+eps) - log(prior+eps)  (see signals.py)
Every policy returns Result(answer, stop_pos, n_probes, reason). stop_pos is in CoT tokens.
"""
from dataclasses import dataclass


@dataclass
class Result:
    answer: str
    stop_pos: int
    n_probes: int
    reason: str


def top(pi):
    a = max(pi, key=pi.get)
    return a, pi[a]


def end_ckpt(item):
    return item["ckpts"][-1]


def _scheme_ckpts(item, scheme):
    """Intermediate checkpoints (excluding t0 and end) used by a policy, in order."""
    def keep(c):
        ts = c["types"]
        if scheme == "wait":       # DEER stops at the string "Wait"
            return "marker:Wait" in ts or "marker:But wait" in ts
        if scheme == "anymarker":
            return any(t.startswith("marker:") for t in ts)
        if scheme == "para":
            return "para" in ts
        if scheme == "fixed128":
            return "fixed128" in ts
        if scheme == "all":
            return True
        raise ValueError(scheme)
    return [c for c in item["ckpts"][1:-1] if keep(c)]


# ---------------- baselines ----------------
def always_think(item):
    a, _ = top(end_ckpt(item)["piV"])
    return Result(a, end_ckpt(item)["pos"], 1, "end")


def no_think(item):
    a, _ = top(item["ckpts"][0]["piV"])
    return Result(a, 0, 1, "t0")


def token_budget(item, B):
    for c in item["ckpts"][1:]:
        if f"budget{B}" in c["types"] or "end" in c["types"]:
            a, _ = top(c["piV"])
            return Result(a, c["pos"], 1, "budget" if "end" not in c["types"] else "end")
    raise AssertionError("no end checkpoint")


def s2f(item, k_w):
    for c in item["ckpts"][1:-1]:
        if c.get("wait_rank") is not None and c["wait_rank"] >= k_w:
            a, _ = top(c["piV"])
            return Result(a, c["pos"], 1, "s2f")
    return always_think(item)


def deer(item, lam, scheme="wait", max_probes=10, strict=True):
    n = 0
    for c in _scheme_ckpts(item, scheme):
        if n >= max_probes:
            break
        n += 1
        a, p = top(c["piV"])
        if (p > lam) if strict else (p >= lam):
            return Result(a, c["pos"], n, "exit")
    r = always_think(item)
    return Result(r.answer, r.stop_pos, n + 1, "end")


def relay_stage1(item, tau, scheme="fixed128", k=2):
    prev, run, n = None, 0, 0
    for c in _scheme_ckpts(item, scheme):
        n += 1
        a, p = top(c["piV"])
        run = run + 1 if a == prev else 1
        prev = a
        if run >= k and p >= tau:
            return Result(a, c["pos"], n, "exit")
    r = always_think(item)
    return Result(r.answer, r.stop_pos, n + 1, "end")


def videoauto_gate(item, tau):
    a0, c0 = top(item["ckpts"][0]["piV"])
    if c0 >= tau:
        return Result(a0, 0, 1, "skip")
    r = always_think(item)
    return Result(r.answer, r.stop_pos, 2, "end")


def hybrid(item, tau, lam, scheme="wait"):
    """The original proposal: VideoAuto-R1-style gate, then DEER."""
    a0, c0 = top(item["ckpts"][0]["piV"])
    if c0 >= tau:
        return Result(a0, 0, 1, "skip")
    r = deer(item, lam, scheme)
    return Result(r.answer, r.stop_pos, r.n_probes + 1, r.reason)


# ---------------- EGEE ----------------
def egee(item, lam0, lam, lam_r, k, gamma0, eta, scheme="wait", use_d1=True, use_d2_check=True,
         use_d3=True, E_key="E"):
    E = item[E_key]
    c0 = item["ckpts"][0]
    a0, conf0 = top(c0["piV"])
    protected = conf0 >= lam_r and E[a0] >= gamma0

    def ok(a):
        return (not protected) or a == a0 or E[a] >= -eta

    n = 1
    if use_d1 and conf0 >= lam0 and E[a0] >= gamma0:
        return Result(a0, 0, n, "D1")

    prev, run = None, 0
    a_star, stop_pos, reason = None, None, None
    for c in _scheme_ckpts(item, scheme) + [end_ckpt(item)]:
        is_end = "end" in c["types"]
        n += 1
        a, conf = top(c["piV"])
        run = run + 1 if a == prev else 1
        prev = a
        if is_end:
            a_star, stop_pos, reason = a, c["pos"], "end"
            break
        if conf >= lam and run >= k and (ok(a) or not use_d2_check):
            a_star, stop_pos, reason = a, c["pos"], "D2"
            break
    if use_d3 and not ok(a_star):
        return Result(a0, stop_pos, n, reason + "+D3")
    return Result(a_star, stop_pos, n, reason)


def conf_revert(item, lam_r, **kw):
    """Ablation A5: revert to a0 whenever reasoning changes a confident first look (no evidence)."""
    c0 = item["ckpts"][0]
    a0, conf0 = top(c0["piV"])
    r = egee(item, lam_r=lam_r, use_d3=False, **kw)
    if conf0 >= lam_r and r.answer != a0:
        return Result(a0, r.stop_pos, r.n_probes, r.reason + "+revert")
    return r


# ---------------- oracles ----------------
def oracle_exit(item):
    """Earliest checkpoint after which the readout never changes again."""
    final, _ = top(end_ckpt(item)["piV"])
    stop = end_ckpt(item)
    for c in reversed(item["ckpts"]):
        if top(c["piV"])[0] != final:
            break
        stop = c
    return Result(final, stop["pos"], 0, "oracle")


def oracle_correct(item):
    for c in item["ckpts"]:
        a, _ = top(c["piV"])
        if a == item["answer"]:
            return Result(a, c["pos"], 0, "oracle")
    r = always_think(item)
    return Result(r.answer, r.stop_pos, 0, "oracle")


def oracle_revert(item):
    a0, _ = top(item["ckpts"][0]["piV"])
    r = always_think(item)
    if a0 == item["answer"] and r.answer != item["answer"]:
        return Result(a0, r.stop_pos, 0, "oracle")
    return Result(r.answer, r.stop_pos, 0, "oracle")
