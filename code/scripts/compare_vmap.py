"""Teammate check (2026-12-15): the V-Map stopping rule and fixed short readouts on our test trajectories.

  python scripts/compare_vmap.py --run-dir ../runs/test_8b_nf4 --early ../runs/early/test_8b.jsonl \
      --frozen configs/frozen_8b.json --out ../runs/early/vmap_test_8b.md

Rules taken unchanged from the teammate repo (scripts/round2_policy.py, README):
  * readout = option-normalized letter distribution after a temporary answer suffix (ours: "\n</think>\n\nAnswer:")
  * valid   = the unrestricted next-token argmax is an option letter
  * V-MAP   = stop at the first of 0/8/16/32/64/128/256/512 reasoning tokens (before the reasoning ends by itself)
              with a valid readout and top-two margin >= .75, else finish the reasoning
  * FixedN  = valid readout at N reasoning tokens, else finish; reasoning that ends before N keeps its own answer
Nothing is tuned on our data: .75 was frozen on the teammate's MMVU dev set with Video-R1-7B.
Readouts at 0/128/256/512 are the stored probes; 8/16/32/64 come from run_early_readouts.py.
Also: rescue/ruin counts against full reasoning and how well a low margin ranks them (the teammate's
headroom analysis), and whether video dependence (with vs without video, same reasoning prefix) adds to it.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from egee import evaluate as EV  # noqa: E402
from egee.io import read_jsonl  # noqa: E402
from egee.policies import Result, always_think  # noqa: E402
from egee.signals import build_policy_items, jsd  # noqa: E402
from eval_frozen import evaluate as eval_ops, mcnemar_exact  # noqa: E402

FULL_SCHED = (0, 8, 16, 32, 64, 128, 256, 512)
SPARSE_SCHED = (0, 128, 256, 512)


def norm(logp):
    p = {L: math.exp(v) for L, v in logp.items()}
    z = sum(p.values())
    return {L: v / z for L, v in p.items()}


def margin(q):
    s = sorted(q.values(), reverse=True)
    return s[0] - (s[1] if len(s) > 1 else 0.0)


def readout_table(it, early):
    """pos -> {"q", "mass", "valid", "qN" (no video, same prefix, if known)} for the positions we have."""
    tab = {}
    for c in it["ckpts"]:
        if c["pos"] == 0 or any(t in c["types"] for t in ("budget128", "budget256", "budget512")):
            q = c["piV"]
            top = max(q.values())
            # stored probes keep only the letter mass; argmax is surely a letter when top*mass >= 1-mass
            tab[c["pos"]] = {"q": q, "mass": c["massV"], "valid": top * c["massV"] >= 1 - c["massV"],
                             "qN": c.get("piN"), "src": "stored"}
    if early:
        for p, x in early.get("V", {}).items():
            p = int(p)
            if p in tab:  # replay of a stored probe: keep the stored numbers, take the exact validity flag
                tab[p]["valid"] = x["valid"]
                tab[p]["replay_q"] = norm(x["logp"])
                continue
            tab[p] = {"q": norm(x["logp"]), "mass": x["mass"], "valid": x["valid"], "src": "early"}
        for p, x in early.get("noV", {}).items():
            if int(p) in tab and int(p) != 0:
                tab[int(p)]["qN"] = norm(x["logp"])
    return tab


def run_rule(it, tab, sched, thr=None, fixed=None):
    """thr: V-MAP margin threshold over `sched`; fixed: a single cut. Returns Result (stop_pos = reasoning tokens)."""
    n = it["n_cot"]
    probes = 0
    cuts = [fixed] if fixed is not None else list(sched)
    for p in cuts:
        if p != 0 and p >= n:  # reasoning already ended by itself: keep its own answer
            break
        if p not in tab:
            raise KeyError(f"{it['id']}: no readout at {p} (n_cot={n})")
        probes += 1
        x = tab[p]
        if not x["valid"]:
            continue
        if fixed is not None or margin(x["q"]) >= thr:
            a = max(x["q"], key=x["q"].get)
            return Result(a, p, probes, "exit")
    r = always_think(it)
    return Result(r.answer, r.stop_pos, probes + 1, "end")


def summarize(items, res):
    c = np.array([r.answer == it["answer"] for it, r in zip(items, res)])
    tok = np.array([r.stop_pos for r in res], dtype=float)
    return {"acc": c.mean(), "correct": c, "tok": tok, "tokens": float(tok.mean()),
            "probes": float(np.mean([r.n_probes for r in res])),
            "exit0": float(np.mean([r.reason == "exit" and r.stop_pos == 0 for r in res])),
            "exits": float(np.mean([r.reason == "exit" for r in res]))}


def paired_row(name, x, refname, y):
    n = len(x["correct"])
    d = x["correct"].astype(float) - y["correct"].astype(float)
    lo, hi = EV.bootstrap_ci(lambda idx: float(d[idx].mean()), n)
    p, x_only, y_only = mcnemar_exact(list(y["correct"]), list(x["correct"]))
    return (f"| {name} | {refname} | {100 * d.mean():+.1f}pt | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {p:.3f} | "
            f"{x_only} / {y_only} |")


def auroc(scores, labels):
    s, l = np.asarray(scores, float), np.asarray(labels, bool)
    if l.sum() == 0 or (~l).sum() == 0:
        return float("nan")
    return EV.auroc(list(s), list(l))


def boot_auroc(scores, labels, B=2000, seed=0):
    s, l = np.asarray(scores, float), np.asarray(labels, bool)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, len(s), len(s))
        v = auroc(s[idx], l[idx])
        if not math.isnan(v):
            vals.append(v)
    return (float(np.percentile(vals, 5)), float(np.percentile(vals, 95))) if vals else (float("nan"),) * 2


def headroom(items, tabs, ref_pos, label):
    """Teammate's analysis with our data: reference readout at ref_pos vs full reasoning."""
    rows, L = [], []
    for it in items:
        tab = tabs[it["id"]]
        if ref_pos != 0 and ref_pos >= it["n_cot"]:
            continue  # reasoning ended before the cut: the two answers are the same by construction
        x = tab.get(ref_pos)
        if x is None:
            continue
        a_ref = max(x["q"], key=x["q"].get)
        a_full = max(it["ckpts"][-1]["piV"], key=it["ckpts"][-1]["piV"].get)
        rc, fc = a_ref == it["answer"], a_full == it["answer"]
        dep = jsd(x["q"], x["qN"]) if x.get("qN") else (jsd(x["q"], it["prior"]) if ref_pos == 0 else float("nan"))
        rows.append({"bench": it["benchmark"], "ref_ok": rc, "full_ok": fc, "neg_margin": -margin(x["q"]),
                     "dep": dep, "valid": x["valid"]})
    L += [f"#### {label}: reference = readout at {ref_pos} reasoning tokens (items whose reasoning reaches it)", "",
          "| subset | n | both right | both wrong | rescue (ref wrong, full right) | ruin (ref right, full wrong) | "
          "AUROC low margin → ref wrong | → rescue vs all | → rescue vs ruin [90% CI] | video dependence → rescue vs ruin |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for b in ["all"] + sorted({r["bench"] for r in rows}):
        sub = [r for r in rows if b == "all" or r["bench"] == b]
        if not sub:
            continue
        both_r = sum(r["ref_ok"] and r["full_ok"] for r in sub)
        both_w = sum((not r["ref_ok"]) and (not r["full_ok"]) for r in sub)
        resc = [r for r in sub if (not r["ref_ok"]) and r["full_ok"]]
        ruin = [r for r in sub if r["ref_ok"] and not r["full_ok"]]
        a_err = auroc([r["neg_margin"] for r in sub], [not r["ref_ok"] for r in sub])
        a_res = auroc([r["neg_margin"] for r in sub], [(not r["ref_ok"]) and r["full_ok"] for r in sub])
        ev = resc + ruin
        lab = [r in resc for r in ev]
        a_rr = auroc([r["neg_margin"] for r in ev], lab)
        ci = boot_auroc([r["neg_margin"] for r in ev], lab)
        deps = [r["dep"] for r in ev]
        a_dep = auroc(deps, lab) if not any(math.isnan(d) for d in deps) else float("nan")
        L.append(f"| {b} | {len(sub)} | {both_r} | {both_w} | {len(resc)} | {len(ruin)} | {a_err:.3f} | {a_res:.3f} | "
                 f"{a_rr:.3f} [{ci[0]:.2f}, {ci[1]:.2f}] | {a_dep:.3f} |")
    return L


REL_BINS = ((0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))


def dependence_by_stratum(items, tabs):
    """Video dependence along the reasoning, split by what reasoning did to the answer (no reasoning -> full).

    Dependence = JSD(readout with video, readout without video after the same reasoning prefix). At 0 the
    no-video readout is the text-only prior. Relative bins average the stored checkpoints in that part of the
    reasoning (excluding 0 and the end)."""
    strata = {"both right": [], "both wrong": [], "rescue": [], "ruin": []}
    for it in items:
        t0 = max(it["ckpts"][0]["piV"], key=it["ckpts"][0]["piV"].get) == it["answer"]
        fu = max(it["ckpts"][-1]["piV"], key=it["ckpts"][-1]["piV"].get) == it["answer"]
        key = "both right" if t0 and fu else "both wrong" if not (t0 or fu) else "rescue" if fu else "ruin"
        tab = tabs[it["id"]]
        row = {"bench": it["benchmark"], "abs0": jsd(it["ckpts"][0]["piV"], it["prior"])}
        for p in (32, 128):
            x = tab.get(p)
            row[f"abs{p}"] = jsd(x["q"], x["qN"]) if x and x.get("qN") and p < it["n_cot"] else float("nan")
        n = max(it["n_cot"], 1)
        for lo, hi in REL_BINS:
            v = [jsd(c["piV"], c["piN"]) for c in it["ckpts"][1:-1]
                 if c.get("piN") and lo < c["pos"] / n <= hi]
            row[f"rel{lo}"] = float(np.mean(v)) if v else float("nan")
        strata[key].append(row)
    cols = ["abs0", "abs32", "abs128"] + [f"rel{lo}" for lo, _ in REL_BINS]
    head = ["at 0 (vs text-only)", "at 32 tokens", "at 128 tokens"] + \
           [f"{int(100 * lo)}–{int(100 * hi)}% of reasoning" for lo, hi in REL_BINS]
    L = ["| subset | stratum | n | " + " | ".join(head) + " |", "|---|---|---|" + "---|" * len(head)]
    for b in ["all"] + sorted({it["benchmark"] for it in items}):
        for k, rows in strata.items():
            sub = [r for r in rows if b == "all" or r["bench"] == b]
            vals = []
            for c in cols:
                v = [r[c] for r in sub if not math.isnan(r[c])]
                vals.append(f"{np.mean(v):.3f}" if v else "—")
            L.append(f"| {b} | {k} | {len(sub)} | " + " | ".join(vals) + " |")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--early", required=True)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frozen = json.load(open(a.frozen))

    items = [it for it in read_jsonl(os.path.join(a.run_dir, "items.jsonl")) if it.get("in_pilot")]
    pol = build_policy_items(items, read_jsonl(os.path.join(a.run_dir, "trajectories.jsonl")),
                             read_jsonl(os.path.join(a.run_dir, "probes.jsonl")), frozen.get("evidence_smoothing_eps", 0.01))
    early = {r["id"]: r for r in read_jsonl(a.early) if "error" not in r}
    errors = [r for r in read_jsonl(a.early) if "error" in r]
    have = [it for it in pol if it["id"] in early]
    L = [f"# V-Map rules on our trajectories — {frozen['model']} ({os.path.basename(a.run_dir)})", "",
         f"items: {len(pol)}; with early readouts: {len(have)}; failed early readouts: {len(errors)}", ""]
    if len(have) < len(pol):
        L += [f"**Only {len(have)} of {len(pol)} items have early readouts; tables below use those items.**", ""]
    pol = have
    tabs = {it["id"]: readout_table(it, early[it["id"]]) for it in pol}

    # replay check: stored vs re-read readouts at 0 and 128
    L += ["## Replay check (stored probe vs re-read, same reasoning prefix)", "",
          "| cut | n | same top answer | max abs prob diff (median / max) | invalid (argmax not a letter) |",
          "|---|---|---|---|---|"]
    for p in (0, 8, 16, 32, 64, 128):
        xs = [tabs[i][p] for i in tabs if p in tabs[i]]
        rep = [x for x in xs if "replay_q" in x]
        inval = sum(not x["valid"] for x in xs)
        if rep:
            same = sum(max(x["q"], key=x["q"].get) == max(x["replay_q"], key=x["replay_q"].get) for x in rep)
            diffs = [max(abs(x["q"][k] - x["replay_q"][k]) for k in x["q"]) for x in rep]
            L.append(f"| {p} | {len(rep)} | {same} | {np.median(diffs):.4f} / {max(diffs):.4f} | {inval} of {len(xs)} |")
        else:
            L.append(f"| {p} | {len(xs)} | (no stored probe) | — | {inval} of {len(xs)} |")

    res = {}
    res["full reasoning (ours B0)"] = summarize(pol, [always_think(it) for it in pol])
    for N in (0, 8, 16, 32, 64, 128, 256, 512):
        res[f"Fixed{N}"] = summarize(pol, [run_rule(it, tabs[it["id"]], None, fixed=N) for it in pol])
    for thr in (0.75, 0.5, 0.9):
        tag = " (teammate's frozen point)" if thr == 0.75 else " (post-hoc sensitivity)"
        res[f"V-MAP margin {thr}{tag}"] = summarize(pol, [run_rule(it, tabs[it["id"]], FULL_SCHED, thr) for it in pol])
    res["V-MAP .75, only 0/128/256/512"] = summarize(pol, [run_rule(it, tabs[it["id"]], SPARSE_SCHED, 0.75) for it in pol])
    res["V-MAP .75, without the 0 readout"] = summarize(pol, [run_rule(it, tabs[it["id"]], FULL_SCHED[1:], 0.75) for it in pol])
    ours = eval_ops(pol, frozen["ops"])
    for (name, op), r in ours.items():
        if op == "OP1":
            res[f"ours frozen: {name}"] = {"acc": r["acc"], "correct": r["correct"], "tok": r["tok"], "tokens": r["tokens"],
                                           "probes": r["probes"], "exit0": float("nan"), "exits": float("nan")}

    L += ["", "## Accuracy and cost (reasoning tokens before the answer; probes = answer readouts)", "",
          "| method | acc | reasoning tokens | probes | stopped early | stopped at 0 |", "|---|---|---|---|---|---|"]
    for k, r in res.items():
        L.append(f"| {k} | {100 * r['acc']:.1f}% | {r['tokens']:.0f} | {r['probes']:.2f} | "
                 f"{'' if math.isnan(r['exits']) else f'{100 * r['exits']:.0f}%'} | "
                 f"{'' if math.isnan(r['exit0']) else f'{100 * r['exit0']:.0f}%'} |")

    refs = ["full reasoning (ours B0)", "Fixed0", "ours frozen: EGEE", "ours frozen: B3_budget"]
    rows = ["V-MAP margin 0.75 (teammate's frozen point)", "Fixed32", "Fixed64", "Fixed128", "Fixed8", "Fixed16"]
    L += ["", "## Paired comparisons (row minus reference; 90% bootstrap CI; exact McNemar)", "",
          "| method | vs | acc diff | 90% CI | McNemar p | only row right / only ref right |", "|---|---|---|---|---|---|"]
    for k in rows:
        for ref in refs:
            if ref in res and k != ref:
                L.append(paired_row(k, res[k], ref, res[ref]))

    for b in sorted({it["benchmark"] for it in pol}):
        idx = np.array([i for i, it in enumerate(pol) if it["benchmark"] == b])
        L += ["", f"### {b} (n={len(idx)})", "", "| method | acc | reasoning tokens |", "|---|---|---|"]
        for k, r in res.items():
            L.append(f"| {k} | {100 * r['correct'][idx].mean():.1f}% | {r['tok'][idx].mean():.0f} |")
    L += ["", "## Rescue / ruin against full reasoning (teammate's headroom analysis on our data)", "",
          "Low margin = 1 − (top-two margin) at the reference readout. 'Video dependence' = JSD between the "
          "readouts with and without the video after the same reasoning prefix (at 0: video vs text-only prior). "
          "AUROC > .5 means the score is higher for rescue than for ruin.", ""]
    L += headroom(pol, tabs, 0, "No reasoning")
    L += [""] + headroom(pol, tabs, 32, "Fixed32")
    L += ["", "## Video dependence along the reasoning, by what reasoning did to the answer", "",
          "Strata compare the answer without reasoning (readout at 0) with the answer after full reasoning. "
          "Dependence = JSD between the readouts with and without the video after the same reasoning prefix "
          "(full re-prefill without the video, not a cache mask). Mean over items; — = no readout there.", ""]
    L += dependence_by_stratum(pol, tabs)

    with open(a.out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
