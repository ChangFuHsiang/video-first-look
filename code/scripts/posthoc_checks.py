"""Post-hoc checks added after the test results were seen (2026-12-14). Not part of the frozen plan.

  python scripts/posthoc_checks.py --out ../runs/posthoc_checks.md

1. Skip check: skip the same number of questions, chosen by "confidence >= 0.9 and evidence >= 0" (what our
   method does) versus by confidence alone (the most confident ones). If evidence helps, the first should be
   more accurate.
2. Same grid without evidence: our method's parameter grid with every evidence condition switched off
   (gamma0 = -inf, eta = +inf), frozen on dev with the same rule (fewest tokens with acc >= always-think - 0.5pt),
   then run once on test and compared with our frozen method.
3. What our frozen method actually does on test: how many questions it skips, stops early, or reverts.
"""
import argparse
import collections
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from egee import evaluate as EV  # noqa: E402
from egee import policies as P  # noqa: E402
from egee.io import read_jsonl  # noqa: E402
from egee.signals import build_policy_items  # noqa: E402

INF = float("inf")
NO_EVIDENCE_GRID = EV.grid(lam0=[0.9, 0.95, 0.97, 0.99, 1.01], lam=[0.85, 0.9, 0.95, 0.97, 0.99], lam_r=[0.8],
                           k=[1, 2], gamma0=[-INF], eta=[INF], scheme=["wait", "para", "fixed128"])
MODELS = [("8B", "runs/dev_8b_nf4", "runs/test_8b_nf4", "code/configs/frozen_8b.json"),
          ("2B", "runs/pilot_2b", "runs/test_2b", "code/configs/frozen_2b.json")]


def mcnemar(ref, row):
    """Exact two-sided McNemar. Returns p, only-row-correct, only-ref-correct."""
    gain = int(sum(bool((not a) and b) for a, b in zip(ref, row)))
    harm = int(sum(bool(a and (not b)) for a, b in zip(ref, row)))
    n = gain + harm
    if n == 0:
        return 1.0, gain, harm
    k = min(gain, harm)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), gain, harm


def load(root, rd, eps):
    items = [i for i in read_jsonl(os.path.join(root, rd, "items.jsonl")) if i.get("in_pilot")]
    return build_policy_items(items, read_jsonl(os.path.join(root, rd, "trajectories.jsonl")),
                              read_jsonl(os.path.join(root, rd, "probes.jsonl")), eps)


def skip_check(items):
    rows = []
    for it in items:
        a0, c0 = P.top(it["ckpts"][0]["piV"])
        rows.append({"c0": c0, "E": it["E"][a0], "ok0": a0 == it["answer"],
                     "okE": P.top(P.end_ckpt(it)["piV"])[0] == it["answer"], "n": it["n_cot"]})
    n = len(rows)
    by_e = {i for i, r in enumerate(rows) if r["c0"] >= 0.9 and r["E"] >= 0}
    by_conf = set(sorted(range(n), key=lambda i: -rows[i]["c0"])[:len(by_e)])
    low = [r for r in rows if r["c0"] >= 0.9 and r["E"] < 0]

    def run(skip):
        ok = [rows[i]["ok0"] if i in skip else rows[i]["okE"] for i in range(n)]
        return ok, sum(0 if i in skip else rows[i]["n"] for i in range(n)) / n

    ok_e, tok_e = run(by_e)
    ok_c, tok_c = run(by_conf)
    p, g, h = mcnemar(ok_c, ok_e)
    return {"n": n, "k": len(by_e), "acc_e": sum(ok_e) / n, "tok_e": tok_e, "acc_c": sum(ok_c) / n, "tok_c": tok_c,
            "only_e": g, "only_c": h, "p": p, "n_low": len(low),
            "low_first": sum(r["ok0"] for r in low) / max(1, len(low)),
            "low_think": sum(r["okE"] for r in low) / max(1, len(low))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    L = ["# Post-hoc checks on the test results (added after test was seen; not part of the frozen plan)", ""]

    L += ["## 1. Does the evidence condition make skipping safer? (same number of skipped questions)", "",
          "| model | split | n | skipped | conf+evidence: acc @ tokens | confidence only: acc @ tokens | "
          "only evidence version right / only confidence version right | p | confident but evidence<0: n, first-look acc, after thinking |",
          "|---|---|---|---|---|---|---|---|---|"]
    cache = {}
    for m, dev_rd, test_rd, fz in MODELS:
        frozen = json.load(open(os.path.join(args.root, fz)))
        eps = frozen.get("evidence_smoothing_eps", 0.01)
        cache[m] = (load(args.root, dev_rd, eps), load(args.root, test_rd, eps), frozen)
        for split, items in (("dev", cache[m][0]), ("test", cache[m][1])):
            s = skip_check(items)
            L.append(f"| {m} | {split} | {s['n']} | {s['k']} | {100 * s['acc_e']:.1f}% @ {s['tok_e']:.0f} | "
                     f"{100 * s['acc_c']:.1f}% @ {s['tok_c']:.0f} | {s['only_e']} / {s['only_c']} | {s['p']:.3f} | "
                     f"{s['n_low']}, {100 * s['low_first']:.1f}%, {100 * s['low_think']:.1f}% |")

    L += ["", "## 2. Same parameter grid with every evidence condition switched off, frozen on dev the same way", "",
          "| model | variant | dev acc @ tokens | test acc @ tokens | params |", "|---|---|---|---|---|"]
    for m, (dev, test, frozen) in cache.items():
        b0 = EV.summarize(dev, EV.run(dev, P.always_think, {}))["acc"]
        rows = [{"params": p, **EV.summarize(dev, EV.run(dev, P.egee, p))} for p in NO_EVIDENCE_GRID]
        op = EV.op1(rows, b0) or max(rows, key=lambda r: (r["acc"], -r["tokens"]))
        met = op["acc"] >= b0 - 0.005
        no_e = EV.summarize(test, EV.run(test, P.egee, op["params"]))
        eg = frozen["ops"]["EGEE"]["OP1"]
        ours = EV.summarize(test, EV.run(test, P.egee, eg["params"]))
        keep = ("lam0", "lam", "k", "scheme")
        L.append(f"| {m} | ours (frozen) | {100 * eg['dev_acc']:.1f}% @ {eg['dev_tokens']:.0f} | "
                 f"{100 * ours['acc']:.1f}% @ {ours['tokens']:.0f} | {json.dumps(eg['params'])} |")
        L.append(f"| {m} | no evidence{'' if met else ' (accuracy floor not met on dev)'} | "
                 f"{100 * op['acc']:.1f}% @ {op['tokens']:.0f} | {100 * no_e['acc']:.1f}% @ {no_e['tokens']:.0f} | "
                 f"{json.dumps({k: op['params'][k] for k in keep})} |")
        p, g, h = mcnemar(no_e["correct"], ours["correct"])
        L.append(f"| {m} | ours vs no evidence on test | | only ours right / only no-evidence right = {g} / {h}, "
                 f"p = {p:.3f} | |")

    L += ["", "## 3. What our frozen method does on test", "",
          "| model | skipped (D1) | stopped early (D2) | ran to the end | reverted to first look (D3) | "
          "acc on skipped | reverts that were right |", "|---|---|---|---|---|---|---|"]
    for m, (dev, test, frozen) in cache.items():
        res = EV.run(test, P.egee, frozen["ops"]["EGEE"]["OP1"]["params"])
        cnt = collections.Counter(r.reason.split("+")[0] for r in res)
        skip = [r.answer == it["answer"] for r, it in zip(res, test) if r.reason == "D1"]
        rev = [r.answer == it["answer"] for r, it in zip(res, test) if r.reason.endswith("+D3")]
        L.append(f"| {m} | {cnt['D1']} | {cnt['D2']} | {cnt['end']} | {len(rev)} | "
                 f"{100 * sum(skip) / max(1, len(skip)):.1f}% | {sum(rev)} / {len(rev)} |")

    with open(args.out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
