"""Report analyses B2, B4, B5, B6 (plan, 2026-12-18). Post-hoc: added after the test results were seen.

  python3 code/scripts/analyze_report.py                      # first inference run (seed 0)
  python3 code/scripts/analyze_report.py --suffix _seed1      # second inference run, same frozen parameters

B2  Upper bound of picking the better of first look / full reasoning per question, and whether any signal that is
    available before reasoning separates questions that reasoning fixes from ones it breaks (AUROC with CIs).
B4  How much removing the video changes the answer distribution along the reasoning (JSD between the readout with
    and without video, same reasoning text), with controls:
      a) each question weighted once (the stored summary pools checkpoints, so long traces dominate);
      b) by dataset and by outcome (reasoning fixed / broke / both right / both wrong);
      c) only checkpoints before the answer has settled (readout already equal to the final answer from there on);
      d) at matched confidence (the JSD of two peaked distributions is small whatever the cause);
      e) the reasoning text alone: accuracy and agreement of the no-video readout given the same reasoning.
B5  Estimated seconds per question for each frozen method: prefill + per-token decode + per-readout cost, with the
    per-token cost fitted on the stored generation times.
B6  Main table split by dataset, with paired tests against full reasoning and S2F.
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from egee import evaluate as EV  # noqa: E402
from egee import policies as P  # noqa: E402
from egee.io import read_jsonl  # noqa: E402
from egee.signals import build_policy_items, jsd  # noqa: E402
from eval_frozen import evaluate, mcnemar_exact  # noqa: E402

MODELS = [("8B", "runs/test_8b_nf4", "code/configs/frozen_8b.json"),
          ("2B", "runs/test_2b", "code/configs/frozen_2b.json")]
NAMES = {"B0_always_think": "推理完", "B1_no_think": "不推理", "B3_budget": "推理上限", "B4_s2f": "S2F",
         "B5_deer": "DEER", "B6_relay1": "定期檢查", "B7_va_gate": "開頭判斷", "B8_hybrid": "開頭判斷＋DEER",
         "EGEE": "我們的方法", "EGEE_zero_tune": "我們的方法（少調參版）"}
BINS = (0, 0.1, 0.25, 0.5, 0.75, 1.01)
BIN_NAMES = ["0–10%", "10–25%", "25–50%", "50–75%", "75–100%"]
B, ALPHA = 2000, 0.10
# measured on the 8B tuning set (docs/09): one extra answer readout costs about 0.1 s, i.e. about 2.4 decode steps
READOUT_IN_TOKENS = 0.1 / 0.042


def pct(x):
    return f"{100 * x:.1f}"


def ci(est, lo, hi, scale=100, fmt="{:.1f}", signed=False):
    f = (lambda v: ("{:+.1f}" if signed else fmt).format(scale * v))
    return f"{f(est)} [{f(lo)}, {f(hi)}]"


def p_txt(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def load(run_dir, frozen):
    items = [it for it in read_jsonl(os.path.join(run_dir, "items.jsonl")) if it.get("in_pilot")]
    return build_policy_items(items, read_jsonl(os.path.join(run_dir, "trajectories.jsonl")),
                              read_jsonl(os.path.join(run_dir, "probes.jsonl")),
                              frozen.get("evidence_smoothing_eps", 0.01))


def margin(pi):
    v = sorted(pi.values(), reverse=True)
    return v[0] - (v[1] if len(v) > 1 else 0.0)


# ---------------- B2 ----------------
def b2(items):
    first_ok = np.array([P.top(it["ckpts"][0]["piV"])[0] == it["answer"] for it in items])
    end_ok = np.array([P.top(P.end_ckpt(it)["piV"])[0] == it["answer"] for it in items])
    best = first_ok | end_ok
    lo, hi = EV.bootstrap_ci(lambda idx: best[idx].mean() - end_ok[idx].mean(), len(items), B, ALPHA)
    out = {"upper": float(best.mean()), "upper_gain": float(best.mean() - end_ok.mean()), "upper_gain_ci": [lo, hi]}
    L = [f"- 每題挑對「第一眼或推理完」的上限：{pct(best.mean())}%，比推理完多 "
         f"{100 * (best.mean() - end_ok.mean()):+.1f} 分，90% CI [{100 * lo:+.1f}, {100 * hi:+.1f}]。", ""]
    disc = [i for i in range(len(items)) if first_ok[i] != end_ok[i]]
    rescue = np.array([end_ok[i] for i in disc])  # True = reasoning fixed it, False = reasoning broke it
    feats = {}
    for i in disc:
        it = items[i]
        pv0 = it["ckpts"][0]["piV"]
        a0, c0 = P.top(pv0)
        for k, v in {"第一眼信心低": -c0, "第一眼前兩名差距小": -margin(pv0),
                     "第一眼答案的影片證據低": -it["E"][a0],
                     "不給影片時的信心低": -P.top(it["prior"])[1],
                     "影片讓答案分布改變大（第一眼 vs 不給影片）": jsd(pv0, it["prior"]),
                     "推理寫得長（推理前不知道，只當參考）": it["n_cot"]}.items():
            feats.setdefault(k, []).append(v)
    L += [f"在推理改變對錯的 {len(disc)} 題裡（改對 {int(rescue.sum())}、改錯 {int((~rescue).sum())}），"
          "各訊號分辨「改對」和「改錯」的 AUROC（0.5 等於亂猜）：", "",
          "| 訊號（數值越大越預測「推理會改對」） | AUROC | 90% CI |", "|---|---|---|"]
    out["rescue_vs_ruin"] = {}
    for k, v in feats.items():
        s = np.asarray(v, float)
        est = EV.auroc(list(s), list(rescue))
        a, b_ = EV.bootstrap_ci(lambda idx: EV.auroc(list(s[idx]), list(rescue[idx]))
                                if 0 < rescue[idx].sum() < len(idx) else float("nan"), len(s), B, ALPHA)
        L.append(f"| {k} | {est:.3f} | [{a:.3f}, {b_:.3f}] |")
        out["rescue_vs_ruin"][k] = [est, a, b_]
    return L, out


# ---------------- B4 ----------------
def rel_bin(pos, n):
    r = pos / max(1, n)
    for j, (lo, hi) in enumerate(zip(BINS, BINS[1:])):
        if lo <= r < hi:
            return j
    return len(BINS) - 2


def settle_pos(it):
    """First checkpoint index from which the with-video readout always equals the final answer."""
    final = P.top(P.end_ckpt(it)["piV"])[0]
    k = len(it["ckpts"]) - 1
    while k > 0 and P.top(it["ckpts"][k - 1]["piV"])[0] == final:
        k -= 1
    return k


def per_item_curve(items, keep=lambda it, j, c: True):
    """Mean JSD per relative-position bin, each question weighted once. Returns per-item arrays (nan if empty)."""
    M = np.full((len(items), len(BIN_NAMES)), np.nan)
    for i, it in enumerate(items):
        acc = defaultdict(list)
        for j, c in enumerate(it["ckpts"]):
            if "piN" not in c or not keep(it, j, c):
                continue
            acc[rel_bin(c["pos"], it["n_cot"])].append(jsd(c["piV"], c["piN"]))
        for b, v in acc.items():
            M[i, b] = np.mean(v)
    return M


def curve_row(name, M):
    means = [np.nanmean(M[:, b]) if np.isfinite(M[:, b]).any() else float("nan") for b in range(M.shape[1])]
    ns = [int(np.isfinite(M[:, b]).sum()) for b in range(M.shape[1])]
    return f"| {name} | " + " | ".join(f"{m:.3f} ({n})" if n else "—" for m, n in zip(means, ns)) + " |", means


def b4(items):
    head = ["| 題目 | " + " | ".join(BIN_NAMES) + " |", "|---|" + "---|" * len(BIN_NAMES)]
    out = {}
    first_ok = [P.top(it["ckpts"][0]["piV"])[0] == it["answer"] for it in items]
    end_ok = [P.top(P.end_ckpt(it)["piV"])[0] == it["answer"] for it in items]

    # pooled (what the stored report shows) vs each question once
    pooled = defaultdict(list)
    for it in items:
        for c in it["ckpts"]:
            if "piN" in c:
                pooled[rel_bin(c["pos"], it["n_cot"])].append(jsd(c["piV"], c["piN"]))
    L = ["**a) 兩種平均方式**（格子裡是平均 JSD，括號是題數或檢查點數）", "", *head,
         "| 檢查點混在一起平均（舊報告的算法） | " + " | ".join(
             f"{np.mean(pooled[b]):.3f} ({len(pooled[b])})" for b in range(len(BIN_NAMES))) + " |"]
    M = per_item_curve(items)
    row, means = curve_row("每題各算一次再平均", M)
    L.append(row)
    out["per_item"] = means
    both = np.isfinite(M[:, 0]) & np.isfinite(M[:, -1])
    d = M[both, -1] - M[both, 0]
    lo, hi = EV.bootstrap_ci(lambda idx: float(d[idx].mean()), len(d), B, ALPHA)
    L += ["", f"同一題「最後 25%」減「最前 10%」：{d.mean():+.3f}，90% CI [{lo:+.3f}, {hi:+.3f}]，"
          f"{len(d)} 題兩段都有檢查點；{100 * np.mean(d < 0):.0f}% 的題目是下降的。", ""]
    out["last_minus_first"] = [float(d.mean()), lo, hi, int(len(d))]

    L += ["**b) 分資料集、分推理結果**（每題算一次）", "", *head]
    groups = [("MMVU", lambda i: items[i]["benchmark"] == "mmvu"),
              ("MVBench", lambda i: items[i]["benchmark"] == "mvbench"),
              ("推理改對", lambda i: (not first_ok[i]) and end_ok[i]),
              ("推理改錯", lambda i: first_ok[i] and not end_ok[i]),
              ("兩者都對", lambda i: first_ok[i] and end_ok[i]),
              ("兩者都錯", lambda i: (not first_ok[i]) and not end_ok[i])]
    out["groups"] = {}
    for name, f in groups:
        idx = [i for i in range(len(items)) if f(i)]
        row, means = curve_row(f"{name}（{len(idx)} 題）", M[idx])
        L.append(row)
        out["groups"][name] = means

    settle = [settle_pos(it) for it in items]
    Mpre = np.full_like(M, np.nan)
    Mpost = np.full_like(M, np.nan)
    for i, it in enumerate(items):
        pre, post = defaultdict(list), defaultdict(list)
        for j, c in enumerate(it["ckpts"]):
            if "piN" not in c:
                continue
            (pre if j < settle[i] else post)[rel_bin(c["pos"], it["n_cot"])].append(jsd(c["piV"], c["piN"]))
        for b, v in pre.items():
            Mpre[i, b] = np.mean(v)
        for b, v in post.items():
            Mpost[i, b] = np.mean(v)
    L += ["", "**c) 答案定下來之前 vs 之後**（「定下來」＝從這個檢查點起，有影片的讀數一直等於最後答案）", "", *head]
    r1, m1 = curve_row("答案還沒定下來", Mpre)
    r2, m2 = curve_row("答案已經定下來", Mpost)
    L += [r1, r2]
    out["pre_settle"], out["post_settle"] = m1, m2
    settle_rel = [it["ckpts"][s]["pos"] / max(1, it["n_cot"]) for it, s in zip(items, settle)]
    L += ["", f"答案定下來的位置（佔推理長度）：中位數 {100 * np.median(settle_rel):.0f}%，"
          f"{100 * np.mean(np.array(settle) == 0):.0f}% 的題目第一眼就已經是最後答案。", ""]
    out["settle_rel_median"] = float(np.median(settle_rel))
    out["settled_at_first_look"] = float(np.mean(np.array(settle) == 0))

    conf_bins = [(0, 0.6), (0.6, 0.9), (0.9, 0.99), (0.99, 1.01)]
    L += ["**d) 同樣信心水準下比較**（依有影片讀數的信心分組；格子是 JSD 平均和檢查點數）", "",
          "| 信心 | " + " | ".join(BIN_NAMES) + " |", "|---|" + "---|" * len(BIN_NAMES)]
    out["conf_matched"] = {}
    for lo_c, hi_c in conf_bins:
        acc = defaultdict(list)
        for it in items:
            for c in it["ckpts"]:
                if "piN" in c and lo_c <= P.top(c["piV"])[1] < hi_c:
                    acc[rel_bin(c["pos"], it["n_cot"])].append(jsd(c["piV"], c["piN"]))
        name = f"{lo_c}–{min(hi_c, 1)}"
        L.append(f"| {name} | " + " | ".join(f"{np.mean(acc[b]):.3f} ({len(acc[b])})" if acc[b] else "—"
                                            for b in range(len(BIN_NAMES))) + " |")
        out["conf_matched"][name] = [float(np.mean(acc[b])) if acc[b] else None for b in range(len(BIN_NAMES))]

    # e) the reasoning text alone
    agree = defaultdict(list)
    for it in items:
        for c in it["ckpts"]:
            if "piN" in c:
                agree[rel_bin(c["pos"], it["n_cot"])].append(P.top(c["piV"])[0] == P.top(c["piN"])[0])
    endN = [it for it in items if "piN" in P.end_ckpt(it)]
    accV = np.mean([P.top(P.end_ckpt(it)["piV"])[0] == it["answer"] for it in endN])
    accN = np.mean([P.top(P.end_ckpt(it)["piN"])[0] == it["answer"] for it in endN])
    prior_acc = np.mean([P.top(it["prior"])[0] == it["answer"] for it in endN])
    L += ["", "**e) 只靠推理文字**（同一段推理，拿掉影片後讀答案）", "",
          "| | " + " | ".join(BIN_NAMES) + " |", "|---|" + "---|" * len(BIN_NAMES),
          "| 有影片和沒影片讀到同一個答案的比例 | " + " | ".join(
              f"{100 * np.mean(agree[b]):.1f}%" for b in range(len(BIN_NAMES))) + " |", "",
          f"推理結束時：有影片 {pct(accV)}%；拿掉影片、只留推理文字 {pct(accN)}%；"
          f"完全不給影片也不給推理 {pct(prior_acc)}%（{len(endN)} 題）。"]
    out["text_only"] = {"agree": [float(np.mean(agree[b])) for b in range(len(BIN_NAMES))],
                        "end_acc_video": float(accV), "end_acc_text_only": float(accN),
                        "prior_acc": float(prior_acc)}
    return L, out


# ---------------- B5 ----------------
def fit_time(run_dir):
    T = read_jsonl(os.path.join(run_dir, "trajectories.jsonl"))
    x = np.array([t["n_cot_tokens"] for t in T], float)
    y = np.array([t["t_generate"] for t in T], float)
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def b5_b6(items, frozen, run_dir):
    a, b = fit_time(run_dir)
    c = READOUT_IN_TOKENS * b
    res = evaluate(items, frozen["ops"])
    keep = [k for k in NAMES if (k, "OP1") in res]
    full = res[("B0_always_think", "OP1")]
    s2f = res[("B4_s2f", "OP1")]
    L = [f"每題時間 ≈ {a:.2f} 秒（看影片和題目）＋ {b:.4f} 秒 × 推理 token ＋ {c:.3f} 秒 × 額外讀答案次數。"
         "前兩項由這次推理的計時用直線擬合；讀答案的成本用 8B 實測的「約等於 2.4 個推理 token」換算。", "",
         "| 方法 | 調參時試的設定數 | 準確率 | 推理 token | 讀答案次數 | 估計秒數 | 和推理完比 | p | 和 S2F 比 | p |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    scans = {"B0_always_think": 1, "B1_no_think": 1, "B3_budget": 5, "B4_s2f": 4, "B5_deer": 6, "B6_relay1": 4,
             "B7_va_gate": 5, "B8_hybrid": 20, "EGEE": 900, "EGEE_zero_tune": 5}
    out = {"time_fit": {"prefill_s": a, "per_token_s": b, "per_readout_s": c}, "methods": {}}
    for k in keep:
        r = res[(k, "OP1")]
        extra = max(0.0, r["probes"] - 1)
        sec = a + b * r["tokens"] + c * extra
        cmp = []
        for ref in (full, s2f):
            if r is ref:
                cmp += ["—", "—"]
                continue
            p, g, h = mcnemar_exact(list(ref["correct"]), list(r["correct"]))
            cmp += [f"{100 * (r['acc'] - ref['acc']):+.1f}（{g}／{h}）", p_txt(p)]
        flag = "" if r["op1_met"] else "*"
        L.append(f"| {NAMES[k]}{flag} | {scans[k]} | {pct(r['acc'])} | {r['tokens']:.0f} | {r['probes']:.2f} | "
                 f"{sec:.1f} | " + " | ".join(cmp) + " |")
        out["methods"][NAMES[k]] = {"acc": r["acc"], "tokens": r["tokens"], "probes": r["probes"], "sec": sec}
    L += ["", "\\* 調參題上沒有設定能做到「準確率不低於推理完減 0.5 分」，改用調參題上準確率最高的設定。",
          "括號是（只有這個方法答對／只有比較對象答對）的題數。", ""]

    # B6: by dataset
    L6 = ["| 方法 | MMVU 準確率 | MMVU token | MMVU 和推理完比 | p | MVBench 準確率 | MVBench token | "
          "MVBench 和推理完比 | p |", "|---|---|---|---|---|---|---|---|---|"]
    per = {}
    for bench in ("mmvu", "mvbench"):
        sub = [it for it in items if it["benchmark"] == bench]
        per[bench] = evaluate(sub, frozen["ops"])
    out["by_dataset"] = {}
    for k in keep:
        cells = []
        for bench in ("mmvu", "mvbench"):
            r, f0 = per[bench][(k, "OP1")], per[bench][("B0_always_think", "OP1")]
            if k == "B0_always_think":
                cells += [pct(r["acc"]), f"{r['tokens']:.0f}", "—", "—"]
            else:
                p, g, h = mcnemar_exact(list(f0["correct"]), list(r["correct"]))
                cells += [pct(r["acc"]), f"{r['tokens']:.0f}", f"{100 * (r['acc'] - f0['acc']):+.1f}（{g}／{h}）",
                          p_txt(p)]
            out["by_dataset"].setdefault(NAMES[k], {})[bench] = {"acc": r["acc"], "tokens": r["tokens"]}
        L6.append(f"| {NAMES[k]} | " + " | ".join(cells) + " |")
    return L, L6, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="", help="'_seed1' for the second inference run")
    args = ap.parse_args()
    tag = args.suffix or "_seed0"
    out_md = f"runs/analysis/report_extra{tag}.md"
    os.makedirs("runs/analysis", exist_ok=True)
    md = [f"# 報告補充分析（{'第一次推理（種子 0）' if not args.suffix else '第二次推理（種子 1）'}）", "",
          "由 `code/scripts/analyze_report.py` 產生，全部是看到測試結果後的事後分析。"
          "信賴區間是 90% bootstrap（以題為單位重抽 2000 次），p 是精確 McNemar 檢定。", ""]
    allres = {}
    for model, run_dir, fz in MODELS:
        run_dir += args.suffix
        frozen = json.load(open(fz))
        items = load(run_dir, frozen)
        l2, o2 = b2(items)
        l4, o4 = b4(items)
        l5, l6, o5 = b5_b6(items, frozen, run_dir)
        allres[model] = {"B2": o2, "B4": o4, "B5_B6": o5, "n": len(items)}
        md += [f"## {model}（{len(items)} 題，`{run_dir}`）", "",
               "### 主表：準確率、花費和檢定（B3、B5）", "", *l5,
               "### 分資料集（B6）", "", *l6, "",
               "### 推理改對和改錯分得出來嗎（B2）", "", *l2, "",
               "### 影片的影響隨推理位置的變化（B4）", "", *l4, ""]
    with open(out_md, "w") as f:
        f.write("\n".join(md) + "\n")
    with open(out_md.replace(".md", ".json"), "w") as f:
        json.dump(allres, f, ensure_ascii=False, indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
