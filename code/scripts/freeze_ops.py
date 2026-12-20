"""Gate B: choose each policy's operating points on dev and freeze them (design doc §7.2).

  python scripts/freeze_ops.py --config configs/dev_8b.json --run-dir runs/dev_8b_nf4 --out configs/frozen_8b.json

OP1 (keep accuracy): among settings with dev acc >= B0 dev acc - 0.5pt, the fewest reasoning tokens.
OP2 (fixed cost):    among settings with tokens <= OP2_FRAC x B0 tokens, the highest acc (ties: fewer tokens).
A policy with no setting that meets OP1 is frozen at its best-accuracy setting and flagged `op1_met: false`.
Oracles are reported for reference but never frozen.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from egee import evaluate as EV  # noqa: E402
from egee.io import load_config, read_jsonl  # noqa: E402
from egee.signals import build_policy_items  # noqa: E402

OP2_FRAC = 0.55  # "about 50% of B0's tokens", with a little slack


def pick_op2(rows, b0_tokens):
    ok = [r for r in rows if r["tokens"] <= OP2_FRAC * b0_tokens]
    return max(ok, key=lambda r: (r["acc"], -r["tokens"])) if ok else None


def slim(r):
    return None if r is None else {"params": r["params"], "dev_acc": round(r["acc"], 4),
                                   "dev_tokens": round(r["tokens"], 1), "dev_probes": round(r["probes"], 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    items = [it for it in read_jsonl(os.path.join(args.run_dir, "items.jsonl")) if it.get("in_pilot")]
    assert all(it["split"] == "dev" for it in items), "freeze must only see dev items"
    pol = build_policy_items(items, read_jsonl(os.path.join(args.run_dir, "trajectories.jsonl")),
                             read_jsonl(os.path.join(args.run_dir, "probes.jsonl")),
                             cfg.get("evidence_smoothing_eps", 0.01))
    missing = len(items) - len(pol)
    rows = EV.sweep(pol)
    b0 = next(r for r in rows if r["policy"] == "B0_always_think")

    ops, oracles = {}, {}
    for name in EV.SWEEPS:
        cand = [r for r in rows if r["policy"] == name]
        if name.startswith("O_"):
            oracles[name] = slim(cand[0])
            continue
        best = EV.op1(cand, b0["acc"])
        top = max(cand, key=lambda r: (r["acc"], -r["tokens"]))
        ops[name] = {"OP1": slim(best or top), "op1_met": best is not None, "OP2": slim(pick_op2(cand, b0["tokens"]))}

    ids = sorted(it["id"] for it in pol)
    out = {
        "frozen_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": cfg["model"], "quantization": cfg.get("quantization"),
        "generation": cfg["generation"], "video": cfg["video"],
        "probe_suffix": cfg["probe"]["suffix"], "evidence_smoothing_eps": cfg.get("evidence_smoothing_eps", 0.01),
        "dev": {"n": len(pol), "n_missing": missing, "ids_sha1": hashlib.sha1("\n".join(ids).encode()).hexdigest(),
                "B0_acc": round(b0["acc"], 4), "B0_tokens": round(b0["tokens"], 1)},
        "rules": {"OP1_tol": 0.005, "OP2_token_frac": OP2_FRAC},
        "ops": ops, "oracles_dev_reference": oracles,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"dev n={len(pol)} (missing {missing}); B0 acc={b0['acc']:.3f} tokens={b0['tokens']:.0f}")
    print(f"{'policy':<24}{'OP1 acc':>8}{'tok':>7}  met  {'OP2 acc':>8}{'tok':>7}")
    for k, v in ops.items():
        o1, o2 = v["OP1"], v["OP2"]
        print(f"{k:<24}{o1['dev_acc']:>8.3f}{o1['dev_tokens']:>7.0f}  {'Y' if v['op1_met'] else 'n'}    "
              + (f"{o2['dev_acc']:>8.3f}{o2['dev_tokens']:>7.0f}" if o2 else "       -      -"))


if __name__ == "__main__":
    main()
