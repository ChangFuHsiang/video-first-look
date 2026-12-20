"""S6: sweeps, pilot checks, Gate A, and the pilot report (design doc §6, §7, §9.6, §10). numpy only."""
import itertools
import math
import statistics
from collections import defaultdict

import numpy as np

from . import policies as P
from .signals import jsd

# ---------------- sweeps (design doc §6.1) ----------------
def grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(axes[k] for k in keys))]


SWEEPS = {
    "B0_always_think": (P.always_think, [{}]),
    "B1_no_think": (P.no_think, [{}]),
    "B3_budget": (P.token_budget, grid(B=[128, 256, 512, 1024, 2048])),
    "B4_s2f": (P.s2f, grid(k_w=[1, 2, 3, 5])),
    "B5_deer": (P.deer, grid(lam=[0.80, 0.85, 0.90, 0.95, 0.97, 0.99])),
    "B6_relay1": (P.relay_stage1, grid(tau=[0.9, 0.95, 0.99, 0.998])),
    "B7_va_gate": (P.videoauto_gate, grid(tau=[0.8, 0.9, 0.95, 0.97, 0.99])),
    "B8_hybrid": (P.hybrid, grid(tau=[0.9, 0.95, 0.97, 0.99], lam=[0.85, 0.9, 0.95, 0.97, 0.99])),
    "EGEE": (P.egee, grid(lam0=[0.9, 0.95, 0.97, 0.99, 1.01], lam=[0.85, 0.9, 0.95, 0.97, 0.99],
                          lam_r=[0.6, 0.8], k=[1, 2], gamma0=[0.0], eta=[0.5, 1.0, 2.0],
                          scheme=["wait", "para", "fixed128"])),
    "EGEE_zero_tune": (P.egee, grid(lam0=[0.97], lam=[0.85, 0.9, 0.95, 0.97, 0.99], lam_r=[0.8], k=[2],
                                    gamma0=[0.0], eta=[1.0])),
    "A3_no_evidence_check": (P.egee, grid(lam0=[1.01], lam=[0.9, 0.95, 0.97], lam_r=[0.8], k=[2], gamma0=[0.0],
                                          eta=[1.0], use_d2_check=[False], use_d3=[False])),
    "A5_conf_revert": (P.conf_revert, grid(lam0=[1.01], lam=[0.9, 0.95, 0.97], lam_r=[0.8], k=[2],
                                           gamma0=[0.0], eta=[1.0])),
    "A6_blank_prior": (P.egee, grid(lam0=[0.97], lam=[0.9, 0.95, 0.97], lam_r=[0.8], k=[2], gamma0=[0.0],
                                    eta=[1.0], E_key=["E_B"])),
    "O_exit": (P.oracle_exit, [{}]),
    "O_correct": (P.oracle_correct, [{}]),
    "O_revert": (P.oracle_revert, [{}]),
}


def run(items, fn, params):
    return [fn(it, **params) for it in items]


def summarize(items, results):
    n = len(items)
    correct = [r.answer == it["answer"] for it, r in zip(items, results)]
    return {"acc": sum(correct) / n, "tokens": sum(r.stop_pos for r in results) / n,
            "probes": sum(r.n_probes for r in results) / n, "n": n, "correct": correct}


def sweep(items):
    rows = []
    for name, (fn, plist) in SWEEPS.items():
        for params in plist:
            if params.get("E_key") == "E_B" and not all("E_B" in it for it in items):
                continue
            s = summarize(items, run(items, fn, params))
            rows.append({"policy": name, "params": params, **{k: v for k, v in s.items() if k != "correct"},
                         "correct": s["correct"]})
    return rows


def pareto(rows):
    pts = sorted(rows, key=lambda r: (r["tokens"], -r["acc"]))
    front, best = [], -1.0
    for r in pts:
        if r["acc"] > best + 1e-12:
            front.append(r)
            best = r["acc"]
    return front


def op1(rows, b0_acc, tol=0.005):
    ok = [r for r in rows if r["acc"] >= b0_acc - tol]
    return min(ok, key=lambda r: (r["tokens"], -r["acc"])) if ok else None


# ---------------- statistics ----------------
def auroc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    allv = sorted((s, i) for i, s in enumerate(pos + neg))
    ranks = [0.0] * len(allv)
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[allv[k][1]] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(ranks[:len(pos)])
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def bootstrap_ci(stat_fn, n_items, B=2000, alpha=0.10, seed=0):
    """stat_fn(idx_array) -> float; resamples items with replacement."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        v = stat_fn(rng.integers(0, n_items, n_items))
        if v == v:
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def fit_logreg(X, y, l2=1.0, iters=50):
    X = np.hstack([np.ones((len(X), 1)), np.asarray(X, float)])
    y = np.asarray(y, float)
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        w -= np.linalg.solve(H, g)
    return w


def cv_auroc(X, y, groups, folds=5, seed=0):
    """Item-grouped cross-validated AUROC of a logistic model."""
    rng = np.random.default_rng(seed)
    ug = sorted(set(groups))
    rng.shuffle(ug)
    fold_of = {g: i % folds for i, g in enumerate(ug)}
    X, y = np.asarray(X, float), np.asarray(y, int)
    scores = np.zeros(len(y))
    for f in range(folds):
        te = np.array([fold_of[g] == f for g in groups])
        if te.all() or (~te).all() or len(set(y[~te])) < 2:
            continue
        w = fit_logreg(X[~te], y[~te])
        scores[te] = np.hstack([np.ones((te.sum(), 1)), X[te]]) @ w
    return auroc(list(scores), list(y))


# ---------------- pilot checks and RQ analyses ----------------
def checks(items):
    massV = [c["massV"] for it in items for c in it["ckpts"]]
    end_match = [P.top(it["ckpts"][-1]["piV"])[0] == it["parsed_answer"]
                 for it in items if it["parsed_answer"] and not it["truncated"]]
    parsed_acc = sum(it["parsed_answer"] == it["answer"] for it in items) / len(items)
    readout_acc = summarize(items, run(items, P.always_think, {}))["acc"]
    blind = sum(P.top(it["prior"])[0] == it["answer"] for it in items) / len(items)
    return {
        "V1_letter_mass_median_V": statistics.median(massV),
        "V1_letter_mass_median_prior": statistics.median(it["massPrior"] for it in items),
        "V2_end_readout_matches_output": (sum(end_match) / len(end_match)) if end_match else float("nan"),
        "V3_B0_acc_parsed": parsed_acc, "V3_B0_acc_readout": readout_acc,
        "V7_truncated_rate": sum(it["truncated"] for it in items) / len(items),
        "V7_parse_fail_rate": sum(it["parsed_answer"] is None for it in items) / len(items),
        "V8_blind_acc": blind,
        "V8_no_think_acc": summarize(items, run(items, P.no_think, {}))["acc"],
    }


def rq1(items):
    out = {}
    groups = defaultdict(list)
    for it in items:
        groups[("all", "all")].append(it)
        groups[("benchmark", it["benchmark"])].append(it)
        groups[("coarse", it["coarse_type"])].append(it)
    for key, its in groups.items():
        b0 = run(its, P.always_think, {})
        oe = run(its, P.oracle_exit, {})
        tok_b0 = sum(r.stop_pos for r in b0)
        c0w = w0c = 0
        for it, r in zip(its, b0):
            a0 = P.top(it["ckpts"][0]["piV"])[0]
            c0w += a0 == it["answer"] and r.answer != it["answer"]
            w0c += a0 != it["answer"] and r.answer == it["answer"]
        out["/".join(key)] = {
            "n": len(its),
            "median_cot": statistics.median(it["n_cot"] for it in its),
            "oracle_exit_saving": 1 - sum(r.stop_pos for r in oe) / tok_b0 if tok_b0 else float("nan"),
            "C0_to_W": c0w / len(its), "W0_to_C": w0c / len(its),
            "acc_t0": summarize(its, run(its, P.no_think, {}))["acc"],
            "acc_end": summarize(its, b0)["acc"],
        }
    return out


def h3a(items, lam0=0.9, gamma0=0.0):
    """Among confident first looks, accuracy when E(a0) >= gamma0 minus when E(a0) < gamma0."""
    sel = []
    for it in items:
        a0, c0 = P.top(it["ckpts"][0]["piV"])
        if c0 >= lam0:
            sel.append((it["E"][a0] >= gamma0, a0 == it["answer"]))

    def stat(idx):
        hi = [sel[i][1] for i in idx if sel[i][0]]
        lo = [sel[i][1] for i in idx if not sel[i][0]]
        return (sum(hi) / len(hi) - sum(lo) / len(lo)) if hi and lo else float("nan")
    n_hi = sum(s[0] for s in sel)
    res = {"n_confident": len(sel), "n_E_high": n_hi, "n_E_low": len(sel) - n_hi,
           "diff": stat(range(len(sel))) if sel else float("nan")}
    res["ci90"] = bootstrap_ci(stat, len(sel)) if sel else (float("nan"),) * 2
    # whole-set AUROC: conf0 alone vs conf0 + E(a0) (item-grouped 5-fold CV, logistic)
    X1, X2, y, g = [], [], [], []
    for it in items:
        a0, c0 = P.top(it["ckpts"][0]["piV"])
        X1.append([logit(c0)])
        X2.append([logit(c0), it["E"][a0]])
        y.append(int(a0 == it["answer"]))
        g.append(it["id"])
    res["auroc_conf0"] = cv_auroc(X1, y, g)
    res["auroc_conf0_plus_E"] = cv_auroc(X2, y, g)
    res["auroc_E_alone"] = auroc([x[1] for x in X2], y)
    return res


def h3b(items, lam_r=0.8, gamma0=0.0, eta=1.0):
    """Reasoning changed a protected first look: is a* with E(a*) < -eta more often wrong?"""
    sel = []
    for it in items:
        a0, c0 = P.top(it["ckpts"][0]["piV"])
        a_star = P.top(it["ckpts"][-1]["piV"])[0]
        if c0 >= lam_r and it["E"][a0] >= gamma0 and a_star != a0:
            sel.append((it["E"][a_star] < -eta, a_star == it["answer"], a0 == it["answer"]))

    def stat(idx):
        neg = [sel[i][1] for i in idx if sel[i][0]]
        rest = [sel[i][1] for i in idx if not sel[i][0]]
        return (sum(rest) / len(rest) - sum(neg) / len(neg)) if neg and rest else float("nan")
    n_neg = sum(s[0] for s in sel)
    return {"n_changed_protected": len(sel), "n_Estar_neg": n_neg,
            "acc_astar_when_E_neg": (sum(s[1] for s in sel if s[0]) / n_neg) if n_neg else float("nan"),
            "acc_a0_when_E_neg": (sum(s[2] for s in sel if s[0]) / n_neg) if n_neg else float("nan"),
            "acc_astar_otherwise": (sum(s[1] for s in sel if not s[0]) / (len(sel) - n_neg))
            if len(sel) > n_neg else float("nan"),
            "diff_otherwise_minus_neg": stat(range(len(sel))) if sel else float("nan"),
            "ci90": bootstrap_ci(stat, len(sel)) if sel else (float("nan"),) * 2}


def h3c(items, scheme="wait"):
    """Pooled intermediate checkpoints: does E(a_t) / CoT-conditioned signals add to conf + stab?"""
    rows = []
    for it in items:
        prev, run_len = None, 0
        for c in P._scheme_ckpts(it, scheme):
            a, p = P.top(c["piV"])
            run_len = run_len + 1 if a == prev else 1
            prev = a
            f = {"conf": logit(p), "stab": run_len, "E": it["E"][a],
                 "y": int(a == it["answer"]), "g": it["id"]}
            if "piN" in c:
                f["jsd"] = jsd(c["piV"], c["piN"])
                f["confN"] = max(c["piN"].values())
            rows.append(f)
    if len(rows) < 20:
        return {"n_ckpts": len(rows)}
    y = [r["y"] for r in rows]
    g = [r["g"] for r in rows]
    out = {"n_ckpts": len(rows),
           "auroc_conf_stab": cv_auroc([[r["conf"], r["stab"]] for r in rows], y, g),
           "auroc_conf_stab_E": cv_auroc([[r["conf"], r["stab"], r["E"]] for r in rows], y, g)}
    if all("jsd" in r for r in rows):
        out["auroc_conf_stab_E_jsd_confN"] = cv_auroc(
            [[r["conf"], r["stab"], r["E"], r["jsd"], r["confN"]] for r in rows], y, g)
    return out


def jsd_by_position(items, bins=(0, 0.1, 0.25, 0.5, 0.75, 1.01)):
    """H6, descriptive only: mean JSD(piV, piN) by relative position in the trace."""
    acc = defaultdict(list)
    for it in items:
        n = max(1, it["n_cot"])
        for c in it["ckpts"]:
            if "piN" not in c:
                continue
            r = c["pos"] / n
            for lo, hi in zip(bins, bins[1:]):
                if lo <= r < hi:
                    acc[f"{lo:.2f}-{min(hi, 1):.2f}"].append(jsd(c["piV"], c["piN"]))
    return {k: (sum(v) / len(v), len(v)) for k, v in sorted(acc.items())}


def gate_a(chk, rq1_res, h3a_res, h3b_res):
    allr = rq1_res["all/all"]
    g = {
        "G1_pipeline": chk["V1_letter_mass_median_V"] >= 0.9
        and (chk["V2_end_readout_matches_output"] >= 0.95 or chk["V2_end_readout_matches_output"] != chk[
            "V2_end_readout_matches_output"])
        and chk["V7_truncated_rate"] <= 0.05 and chk["V7_parse_fail_rate"] <= 0.02,
        "G2_efficiency_room": allr["median_cot"] >= 300 and allr["oracle_exit_saving"] >= 0.30,
        "G3_revision_room": any(v["C0_to_W"] >= 0.03 for k, v in rq1_res.items() if k.startswith("benchmark/")),
        "G4_signal": (h3a_res["diff"] >= 0.05 and h3a_res["ci90"][0] > 0)
        or (h3b_res["diff_otherwise_minus_neg"] >= 0.05 and h3b_res["ci90"][0] > 0),
    }
    return g
