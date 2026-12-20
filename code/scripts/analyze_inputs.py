"""Input and readout analyses on the test set (plan step B1, 2026-12-18). Post-hoc: added after the test results.

  python3 code/scripts/analyze_inputs.py --out runs/analysis/inputs.md

Every number comes from the stored readouts (probes.jsonl); no model is run. Four analyses per model:

1. Input table: accuracy with no video (question and options only), black frames, the real video before any
   reasoning (first look) and after full reasoning, by dataset. Paired differences with 90% bootstrap CIs
   (questions resampled) and exact McNemar tests.
2. Reasoning by question type: questions split by whether the no-video readout is already right, and if so
   whether it is confident (>= 0.5) or a guess. Accuracy before and after reasoning, gains and harms.
3. Selective answering: answer only the most confident X% of questions. Compares first-look confidence with
   after-reasoning confidence as the ranking score, and AUROC of each for its own correctness.
4. Combining the first look and the full-reasoning readout (pick the more confident one, weighted average of
   log-probabilities, minus a multiple of the no-video log-probabilities). The rule is chosen on the tuning set
   and applied once to the test set.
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

MODELS = [("8B", "runs/dev_8b_nf4", "runs/test_8b_nf4"), ("2B", "runs/pilot_2b", "runs/test_2b")]
SUBSETS = [("全部", None), ("MMVU", "mmvu"), ("MVBench", "mvbench")]
B = 2000
ALPHA = 0.10


# ---------------- loading ----------------
def norm(logp):
    m = max(logp.values())
    z = m + math.log(sum(math.exp(v - m) for v in logp.values()))
    return {k: v - z for k, v in logp.items()}


def top(logp):
    k = max(logp, key=logp.get)
    return k, math.exp(logp[k])


def load(run):
    items = {it["id"]: it for it in read_jsonl(f"{run}/items.jsonl")}
    rows = []
    for p in read_jsonl(f"{run}/probes.jsonl"):
        it = items[p["id"]]
        r = {"id": p["id"], "gold": it["answer"], "bench": it["benchmark"], "n_opts": len(it["options"]),
             "prior": norm(p["prior"]["logp"]), "blank": norm(p["blank0"]["logp"]),
             "first": norm(p["ckpts"][0]["V"]["logp"]), "end": norm(p["ckpts"][-1]["V"]["logp"])}
        for k in ("prior", "blank", "first", "end"):
            r[k + "_ans"], r[k + "_conf"] = top(r[k])
            r[k + "_ok"] = r[k + "_ans"] == r["gold"]
        rows.append(r)
    return rows


# ---------------- statistics ----------------
def mcnemar(ref, row):
    """Exact two-sided McNemar. Returns p, only-row-correct, only-ref-correct."""
    gain = int(sum(bool((not a) and b) for a, b in zip(ref, row)))
    harm = int(sum(bool(a and (not b)) for a, b in zip(ref, row)))
    n = gain + harm
    if n == 0:
        return 1.0, gain, harm
    k = min(gain, harm)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), gain, harm


def acc_ci(ok):
    a = np.asarray(ok, float)
    lo, hi = EV.bootstrap_ci(lambda idx: a[idx].mean(), len(a), B, ALPHA)
    return a.mean(), lo, hi


def diff_ci(ref, row):
    a, b = np.asarray(ref, float), np.asarray(row, float)
    lo, hi = EV.bootstrap_ci(lambda idx: b[idx].mean() - a[idx].mean(), len(a), B, ALPHA)
    return b.mean() - a.mean(), lo, hi


def auroc_ci(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    est = EV.auroc(list(s), list(y))
    lo, hi = EV.bootstrap_ci(lambda idx: EV.auroc(list(s[idx]), list(y[idx]))
                             if 0 < y[idx].sum() < len(idx) else float("nan"), len(s), B, ALPHA)
    return est, lo, hi


def pct(x):
    return f"{100 * x:.1f}"


def ci_txt(est, lo, hi, signed=False):
    f = (lambda v: f"{100 * v:+.1f}") if signed else pct
    return f"{f(est)} [{f(lo)}, {f(hi)}]"


def p_txt(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ---------------- 1. input table ----------------
def input_table(rows):
    out = ["| 題目 | 題數 | 亂猜 | 不給影片 | 全黑畫面 | 第一眼 | 推理完 |", "|---|---|---|---|---|---|---|"]
    diffs = ["| 題目 | 比較 | 差距（分） | 90% CI | 改對／改錯 | p |", "|---|---|---|---|---|---|"]
    data = {}
    for name, b in SUBSETS:
        R = [r for r in rows if b is None or r["bench"] == b]
        chance = sum(1 / r["n_opts"] for r in R) / len(R)
        cells = {k: acc_ci([r[k + "_ok"] for r in R]) for k in ("prior", "blank", "first", "end")}
        out.append(f"| {name} | {len(R)} | {pct(chance)} | " + " | ".join(ci_txt(*cells[k]) for k in
                                                                         ("prior", "blank", "first", "end")) + " |")
        data[name] = {"n": len(R), "chance": chance, **{k: cells[k] for k in cells}}
        for label, ref, row in [("看影片的效果：不給影片 → 第一眼", "prior", "first"),
                                ("全黑畫面 vs 不給影片", "prior", "blank"),
                                ("推理的效果：第一眼 → 推理完", "first", "end")]:
            a, c = [r[ref + "_ok"] for r in R], [r[row + "_ok"] for r in R]
            d, lo, hi = diff_ci(a, c)
            p, g, h = mcnemar(a, c)
            diffs.append(f"| {name} | {label} | {100 * d:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {g}／{h} | "
                         f"{p_txt(p)} |")
            data[name][f"{ref}->{row}"] = {"diff": d, "ci": [lo, hi], "gain": g, "harm": h, "p": p}
    return out, diffs, data


# ---------------- 2. reasoning by question type ----------------
GROUPS = [("不看影片就有把握答對（信心 ≥ 0.5）", lambda r: r["prior_ok"] and r["prior_conf"] >= 0.5),
          ("不看影片猜中（信心 < 0.5）", lambda r: r["prior_ok"] and r["prior_conf"] < 0.5),
          ("不看影片答錯（需要影片）", lambda r: not r["prior_ok"])]


def by_type(rows):
    out = ["| 題目類型 | 題數 | 第一眼 | 推理完 | 推理的效果（分） | 90% CI | 改對／改錯 | p |",
           "|---|---|---|---|---|---|---|---|"]
    data = {}
    for name, f in GROUPS:
        R = [r for r in rows if f(r)]
        a, c = [r["first_ok"] for r in R], [r["end_ok"] for r in R]
        d, lo, hi = diff_ci(a, c)
        p, g, h = mcnemar(a, c)
        out.append(f"| {name} | {len(R)} | {pct(np.mean(a))} | {pct(np.mean(c))} | {100 * d:+.1f} | "
                   f"[{100 * lo:+.1f}, {100 * hi:+.1f}] | {g}／{h} | {p_txt(p)} |")
        data[name] = {"n": len(R), "first": float(np.mean(a)), "end": float(np.mean(c)), "diff": d,
                      "ci": [lo, hi], "gain": g, "harm": h, "p": p}
    # does reasoning help the "needs video" questions more than the "answerable without video" ones?
    need = np.array([not r["prior_ok"] for r in rows])
    eff = np.array([float(r["end_ok"]) - float(r["first_ok"]) for r in rows])

    def gap(idx):
        n, e = need[idx], eff[idx]
        if n.all() or (~n).all():
            return float("nan")
        return e[n].mean() - e[~n].mean()
    lo, hi = EV.bootstrap_ci(gap, len(rows), B, ALPHA)
    est = eff[need].mean() - eff[~need].mean()
    data["needs_video_minus_answerable"] = {"diff": est, "ci": [lo, hi]}
    note = (f"推理的效果在「需要影片」的題目比「不看影片也答對」的題目多 {100 * est:+.1f} 分，"
            f"90% CI [{100 * lo:+.1f}, {100 * hi:+.1f}]。")
    return out, note, data


# ---------------- 3. selective answering ----------------
COVERAGES = (1.0, 0.8, 0.6, 0.4)


def selective_acc(ok, score, cov):
    k = max(1, int(round(cov * len(ok))))
    order = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(np.asarray(ok, float)[order].mean())


def selective(rows):
    first_ok = np.array([r["first_ok"] for r in rows], float)
    end_ok = np.array([r["end_ok"] for r in rows], float)
    first_c = np.array([r["first_conf"] for r in rows])
    end_c = np.array([r["end_conf"] for r in rows])
    variants = [("第一眼的答案，用第一眼信心挑", first_ok, first_c),
                ("推理完的答案，用推理後信心挑", end_ok, end_c),
                ("推理完的答案，用第一眼信心挑", end_ok, first_c)]
    out = ["| 做法 | " + " | ".join(f"回答 {int(c * 100)}%" for c in COVERAGES) + " |",
           "|---|" + "---|" * len(COVERAGES)]
    data = {}
    for name, ok, sc in variants:
        accs = [selective_acc(ok, sc, c) for c in COVERAGES]
        out.append(f"| {name} | " + " | ".join(pct(a) for a in accs) + " |")
        data[name] = accs
    # paired difference at 60% coverage: end answers ranked by end confidence vs by first-look confidence
    def d60(idx):
        return selective_acc(end_ok[idx], first_c[idx], 0.6) - selective_acc(end_ok[idx], end_c[idx], 0.6)
    lo, hi = EV.bootstrap_ci(d60, len(rows), B, ALPHA)
    est = d60(np.arange(len(rows)))
    data["end_answers_at60_firstconf_minus_endconf"] = {"diff": est, "ci": [lo, hi]}
    au_first = auroc_ci(first_c, first_ok.astype(bool))
    au_end = auroc_ci(end_c, end_ok.astype(bool))
    au_cross = auroc_ci(first_c, end_ok.astype(bool))
    data["auroc"] = {"first_conf_first_ok": au_first, "end_conf_end_ok": au_end, "first_conf_end_ok": au_cross}
    sat = float(np.mean(end_c >= 0.99))
    data["end_conf_ge_0.99"] = sat
    notes = [
        f"回答 60% 時，推理完的答案改用第一眼信心來挑，準確率差 {100 * est:+.1f} 分，"
        f"90% CI [{100 * lo:+.1f}, {100 * hi:+.1f}]。",
        f"信心分辨自己對錯的能力（AUROC）：第一眼信心對第一眼答案 {au_first[0]:.3f} "
        f"[{au_first[1]:.3f}, {au_first[2]:.3f}]；推理後信心對推理完答案 {au_end[0]:.3f} "
        f"[{au_end[1]:.3f}, {au_end[2]:.3f}]；第一眼信心對推理完答案 {au_cross[0]:.3f} "
        f"[{au_cross[1]:.3f}, {au_cross[2]:.3f}]。",
        f"推理完的信心 ≥ 0.99 的題目佔 {pct(sat)}%。",
    ]
    return out, notes, data


# ---------------- 4. combining first look and full reasoning ----------------
def combo_answer(r, w, a):
    """w: weight on the first look (0 = full reasoning only); a: how much no-video log-prob to subtract."""
    s = {k: w * r["first"][k] + (1 - w) * r["end"][k] - a * r["prior"][k] for k in r["end"]}
    return max(s, key=s.get)


def pick_more_confident(r):
    return r["first_ans"] if r["first_conf"] > r["end_conf"] else r["end_ans"]


def combine(dev, test):
    grid = [(w, a) for w in np.round(np.arange(0, 1.01, 0.1), 2) for a in (0.0, 0.1, 0.2, 0.3, 0.5)]

    def acc(rows, f):
        return float(np.mean([f(r) == r["gold"] for r in rows]))
    # best on dev; ties go to the rule closest to plain full reasoning (smallest w, then smallest a)
    best = max(grid, key=lambda g: (round(acc(dev, lambda r: combo_answer(r, *g)), 6), -g[0], -g[1]))
    full = [r["end_ok"] for r in test]
    rules = [("推理完（對照）", lambda r: r["end_ans"]),
             ("挑信心比較高的", pick_more_confident),
             ("平均（各半）", lambda r: combo_answer(r, 0.5, 0.0)),
             (f"調參題上挑的最佳組合（第一眼權重 {best[0]}，扣不給影片 {best[1]}）",
              lambda r: combo_answer(r, *best))]
    out = ["| 做法 | 調參題 | 測試題 | 和推理完答案不同的題數 | 改對／改錯 | p |", "|---|---|---|---|---|---|"]
    data = {"best": best}
    for name, f in rules:
        ok = [f(r) == r["gold"] for r in test]
        changed = sum(f(r) != r["end_ans"] for r in test)
        p, g, h = mcnemar(full, ok)
        out.append(f"| {name} | {pct(acc(dev, f))} | {pct(np.mean(ok))} | {changed} | {g}／{h} | {p_txt(p)} |")
        data[name] = {"dev": acc(dev, f), "test": float(np.mean(ok)), "changed": changed, "gain": g, "harm": h,
                      "p": p}
    return out, data


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/analysis/inputs.md")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    md = ["# 輸入對照與讀數分析（測試題，計劃 B1）", "",
          "由 `code/scripts/analyze_inputs.py` 產生。全部是看到測試結果後才做的事後分析。",
          "信賴區間是 90% bootstrap（以題為單位重抽 2000 次）；p 是逐題配對的精確 McNemar 檢定。", ""]
    allres = {}
    for model, dev_dir, test_dir in MODELS:
        rows, dev = load(test_dir), load(dev_dir)
        t1, d1, r1 = input_table(rows)
        t2, n2, r2 = by_type(rows)
        t3, n3, r3 = selective(rows)
        t4, r4 = combine(dev, rows)
        allres[model] = {"inputs": r1, "by_type": r2, "selective": r3, "combine": r4}
        md += [f"## {model}", "",
               "### 1. 只改輸入的答對率（%，括號是 90% CI）", "", *t1, "", *d1, "",
               "### 2. 推理在不同題目上的效果", "", *t2, "", n2, "",
               "### 3. 只回答有把握的題目（答對率 %）", "", *t3, "", *[f"- {x}" for x in n3], "",
               "### 4. 合併第一眼和推理完的讀數", "", *t4, ""]
    with open(args.out, "w") as f:
        f.write("\n".join(md) + "\n")
    with open(args.out.replace(".md", ".json"), "w") as f:
        json.dump(allres, f, ensure_ascii=False, indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
