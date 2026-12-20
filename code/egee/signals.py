"""S4: turn logged probes into per-item policy inputs and signals (design doc §4.3).

probes.jsonl record (written by scripts/run_pilot.py, stage `probe`):
  {"id", "ckpts": [{"pos", "types", "wait_rank",
                    "V":   {"logp": {L: lp}, "mass": m},
                    "noV": {"logp": ..., "mass": ...} | null}],   # noV = no video, same CoT (analysis only)
   "prior":  {"logp", "mass"},   # no video, empty think
   "blank0": {"logp", "mass"}}   # black frames, empty think
"""
import math
import re

ANS_RE = [re.compile(r"\\boxed\{\s*\(?([A-H])\)?"), re.compile(r"(?:answer|Answer)\s*(?:is|:)?\s*\(?([A-H])\b"),
          re.compile(r"^\s*\(?([A-H])[\).:\s]", re.M), re.compile(r"\b([A-H])\b")]


def parse_answer(text, letters):
    for rx in ANS_RE:
        for m in rx.finditer(text or ""):
            if m.group(1) in letters:
                return m.group(1)
    return None


def probs(logp):
    return {L: math.exp(v) for L, v in logp.items()}


def evidence(piV0, prior, eps=0.01):
    return {L: math.log(piV0[L] + eps) - math.log(prior[L] + eps) for L in piV0}


def jsd(p, q):
    def kl(a, b):
        return sum(a[L] * math.log(a[L] / b[L]) for L in a if a[L] > 0 and b[L] > 0)
    m = {L: 0.5 * (p[L] + q[L]) for L in p}
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def build_policy_items(items, trajs, probes, eps=0.01):
    """Join the three logs on id. Items without a probe record are skipped."""
    by_traj = {t["id"]: t for t in trajs}
    by_probe = {p["id"]: p for p in probes}
    out = []
    for it in items:
        pr, tr = by_probe.get(it["id"]), by_traj.get(it["id"])
        if pr is None or tr is None:
            continue
        letters = sorted(pr["ckpts"][0]["V"]["logp"])
        ckpts = []
        for c in pr["ckpts"]:
            ck = {"pos": c["pos"], "types": c["types"], "wait_rank": c.get("wait_rank"),
                  "piV": probs(c["V"]["logp"]), "massV": c["V"]["mass"]}
            if c.get("noV"):
                ck["piN"] = probs(c["noV"]["logp"])
                ck["massN"] = c["noV"]["mass"]
            ckpts.append(ck)
        prior = probs(pr["prior"]["logp"])
        piV0 = ckpts[0]["piV"]
        rec = {
            "id": it["id"], "benchmark": it["benchmark"], "coarse_type": it["coarse_type"],
            "task_type": it["task_type"], "split": it["split"], "answer": it["answer"],
            "ckpts": ckpts, "prior": prior, "massPrior": pr["prior"]["mass"],
            "E": evidence(piV0, prior, eps), "E_raw": evidence(piV0, prior, 0.0 + 1e-12),
            "n_cot": tr["n_cot_tokens"], "truncated": tr["truncated"],
            "parsed_answer": parse_answer(tr.get("answer_text", ""), letters),
        }
        if pr.get("blank0"):
            rec["blank0"] = probs(pr["blank0"]["logp"])
            rec["E_B"] = evidence(piV0, rec["blank0"], eps)
        out.append(rec)
    return out
