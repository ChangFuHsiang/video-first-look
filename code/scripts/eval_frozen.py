"""Evaluate the frozen operating points on the test split (run once; nothing is re-tuned here).

  python scripts/eval_frozen.py --frozen configs/frozen_8b.json --run-dir runs/test_8b_nf4 --out runs/test_8b_nf4/frozen_eval.md

For every policy and operating point (OP1, OP2) it applies the params frozen on dev and reports
accuracy, mean reasoning tokens and probes, then paired comparisons against the reference policies:
accuracy difference with a 90% item bootstrap CI and an exact McNemar p-value, and the token ratio.
Also prints the same numbers per benchmark.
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
from egee.signals import build_policy_items  # noqa: E402

REFS = ["B0_always_think", "B3_budget", "B4_s2f", "B5_deer"]


def mcnemar_exact(a, b):
    """Two-sided exact McNemar on paired booleans."""
    # plain Python ints: numpy int64 makes 2 ** n overflow once n >= 63
    n01 = int(sum(bool((not x) and y) for x, y in zip(a, b)))
    n10 = int(sum(bool(x and (not y)) for x, y in zip(a, b)))
    n = n01 + n10
    if n == 0:
        return 1.0, n01, n10
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p), n01, n10


def evaluate(items, ops):
    out = {}
    for name, v in ops.items():
        fn = EV.SWEEPS[name][0]
        for op in ("OP1", "OP2"):
            if not v.get(op):
                continue
            res = EV.run(items, fn, v[op]["params"])
            s = EV.summarize(items, res)
            out[(name, op)] = {"acc": s["acc"], "tokens": s["tokens"], "probes": s["probes"],
                               "correct": np.array(s["correct"]),
                               "tok": np.array([r.stop_pos for r in res], dtype=float),
                               "dev_acc": v[op]["dev_acc"], "dev_tokens": v[op]["dev_tokens"],
                               "op1_met": v.get("op1_met", True)}
    return out


def paired(x, y):
    """x, y: result dicts. acc diff x−y with CI, McNemar p, token ratio x/y."""
    n = len(x["correct"])
    d = x["correct"].astype(float) - y["correct"].astype(float)
    lo, hi = EV.bootstrap_ci(lambda idx: float(d[idx].mean()), n)
    p, n01, n10 = mcnemar_exact(list(y["correct"]), list(x["correct"]))
    ratio = x["tokens"] / y["tokens"] if y["tokens"] else float("nan")
    return {"diff": float(d.mean()), "ci": (lo, hi), "p": p, "x_only": n01, "y_only": n10, "tok_ratio": ratio}


def pct(v):
    return f"{100 * v:.1f}%"


def table(res, title):
    L = [f"### {title}", "", "| policy | OP | test acc | test tokens | probes | dev acc | dev tokens |",
         "|---|---|---|---|---|---|---|"]
    for (name, op), r in res.items():
        flag = "" if r["op1_met"] or op == "OP2" else " (OP1 not met on dev)"
        L.append(f"| {name}{flag} | {op} | {pct(r['acc'])} | {r['tokens']:.0f} | {r['probes']:.2f} | "
                 f"{pct(r['dev_acc'])} | {r['dev_tokens']:.0f} |")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    frozen = json.load(open(args.frozen))

    items = [it for it in read_jsonl(os.path.join(args.run_dir, "items.jsonl")) if it.get("in_pilot")]
    assert all(it["split"] == "test" for it in items), "this script is for the test split"
    pol = build_policy_items(items, read_jsonl(os.path.join(args.run_dir, "trajectories.jsonl")),
                             read_jsonl(os.path.join(args.run_dir, "probes.jsonl")),
                             frozen.get("evidence_smoothing_eps", 0.01))
    dev_ids = frozen["dev"]["ids_sha1"]
    L = [f"# Frozen operating points on test — {frozen['model']}", "",
         f"test items with trajectories+probes: {len(pol)} of {len(items)}; frozen at {frozen['frozen_at']} "
         f"(dev n={frozen['dev']['n']}, ids sha1 {dev_ids[:10]}…)", ""]

    res = evaluate(pol, frozen["ops"])
    L += table(res, "All test items")

    L += ["", "### Paired comparisons (row policy minus reference), all test items", "",
          "| policy | OP | vs | acc diff | 90% CI | McNemar p | only row correct / only ref correct | token ratio |",
          "|---|---|---|---|---|---|---|---|"]
    for (name, op), r in res.items():
        for ref in REFS:
            if ref == name or (ref, "OP1") not in res:
                continue
            refop = "OP1"
            c = paired(r, res[(ref, refop)])
            L.append(f"| {name} | {op} | {ref} {refop} | {100 * c['diff']:+.1f}pt | "
                     f"[{100 * c['ci'][0]:+.1f}, {100 * c['ci'][1]:+.1f}] | {c['p']:.3f} | "
                     f"{c['x_only']} / {c['y_only']} | {c['tok_ratio']:.2f} |")

    for b in sorted({it["benchmark"] for it in pol}):
        sub = [it for it in pol if it["benchmark"] == b]
        L += [""] + table(evaluate(sub, frozen["ops"]), f"{b} (n={len(sub)}; dev columns are all-dev numbers)")

    oracles = {name: EV.summarize(pol, EV.run(pol, EV.SWEEPS[name][0], {})) for name in frozen["oracles_dev_reference"]}
    L += ["", "### Oracles on test (reference only)", "", "| oracle | acc | tokens |", "|---|---|---|"]
    L += [f"| {k} | {pct(v['acc'])} | {v['tokens']:.0f} |" for k, v in oracles.items()]

    with open(args.out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
