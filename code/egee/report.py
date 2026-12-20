"""Pilot report: checks V1-V8, RQ1, H3a/b/c, H6, sweeps, Pareto, Gate A (design doc §10)."""
import json
import os

from . import evaluate as EV
from . import policies as P
from .signals import build_policy_items, probs


def _fmt(x):
    if isinstance(x, float):
        return "nan" if x != x else f"{x:.3f}"
    if isinstance(x, (tuple, list)):
        return "[" + ", ".join(_fmt(v) for v in x) + "]"
    return str(x)


def _table(rows, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def plot_pareto(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = [n for n in EV.SWEEPS if not n.startswith("O_")]
    for name in names:
        pts = [r for r in rows if r["policy"] == name]
        if not pts:
            continue
        front = EV.pareto(pts)
        ax.plot([max(r["tokens"], 1) for r in front], [r["acc"] for r in front], marker="o", ms=3,
                label=name, lw=2 if name.startswith("EGEE") else 1)
    ax.set_xscale("log")
    ax.set_xlabel("mean reasoning tokens (log)")
    ax.set_ylabel("accuracy")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def write_report(cfg, items, trajs, probes, instruct, out_dir):
    pitems = [it for it in items if it.get("in_pilot")]
    pol = build_policy_items(pitems, trajs, probes, cfg.get("evidence_smoothing_eps", 0.01))
    if not pol:
        raise SystemExit("no items with both trajectories and probes")
    chk = EV.checks(pol)
    r1 = EV.rq1(pol)
    a = EV.h3a(pol)
    b = EV.h3b(pol)
    c = EV.h3c(pol)
    j = EV.jsd_by_position(pol)
    rows = EV.sweep(pol)
    with open(os.path.join(out_dir, "sweep.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "correct"}) + "\n")
    has_plot = plot_pareto(rows, os.path.join(out_dir, "pareto.png"))
    gate = EV.gate_a(chk, r1, a, b)

    b0 = next(r for r in rows if r["policy"] == "B0_always_think")
    op_rows = []
    for name in EV.SWEEPS:
        cand = [r for r in rows if r["policy"] == name]
        best = EV.op1(cand, b0["acc"])
        if best:
            op_rows.append({"policy": name, "acc": best["acc"], "tokens": best["tokens"], "probes": best["probes"],
                            "params": json.dumps(best["params"])})
        else:
            top = max(cand, key=lambda r: r["acc"])
            op_rows.append({"policy": name + " (no OP1; best acc)", "acc": top["acc"], "tokens": top["tokens"],
                            "probes": top["probes"], "params": json.dumps(top["params"])})

    inst = {r["id"]: r for r in instruct}
    b2 = [P.top(probs(inst[it["id"]]["V"]["logp"]))[0] == it["answer"] for it in pol if it["id"] in inst]

    L = [f"# Pilot report — {cfg['run_name']}", "",
         f"model: `{cfg['model']}`; items analysed: {len(pol)} "
         f"(by benchmark: " + ", ".join(f"{k}={sum(it['benchmark'] == k for it in pol)}"
                                         for k in sorted({it['benchmark'] for it in pol})) + ")",
         "", "> Pilot = dev only. Every number here is exploratory (design doc §7.2).", "",
         "## Gate A", "", _table([{"gate": k, "pass": v} for k, v in gate.items()], ["gate", "pass"]), "",
         "## Pipeline checks (V1–V8)", "", _table([{"check": k, "value": v} for k, v in chk.items()],
                                                  ["check", "value"]), "",
         f"B2 (Instruct direct answer) accuracy: {_fmt(sum(b2) / len(b2)) if b2 else 'not run'}", "",
         "## RQ1 phenomena", "",
         _table([{"group": k, **v} for k, v in r1.items()],
                ["group", "n", "median_cot", "oracle_exit_saving", "acc_t0", "acc_end", "C0_to_W", "W0_to_C"]), "",
         "## RQ2 signals", "", "**H3a** confident first looks (conf0 ≥ 0.9): accuracy(E≥0) − accuracy(E<0)", "",
         "```", json.dumps(a, indent=1, default=str), "```", "",
         "**H3b** reasoning changed a protected first look: accuracy(a*, E(a*) ≥ −η) − accuracy(a*, E(a*) < −η)",
         "", "```", json.dumps(b, indent=1, default=str), "```", "",
         "**H3c** pooled \"Wait\" checkpoints, item-grouped 5-fold CV AUROC", "",
         "```", json.dumps(c, indent=1, default=str), "```", "",
         "**H6** (descriptive, confounded — design doc §1.2) mean JSD(π_V, π_∅) by relative position:", "",
         "```", json.dumps(j, indent=1), "```", "",
         "## Policies at OP1 (fewest tokens with acc ≥ B0 − 0.5pt, chosen on these same items)", "",
         _table(op_rows, ["policy", "acc", "tokens", "probes", "params"]), "",
         "![pareto](pareto.png)" if has_plot else "(matplotlib missing: no plot)", ""]
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L[:12]))
    print("report ->", os.path.join(out_dir, "report.md"))
