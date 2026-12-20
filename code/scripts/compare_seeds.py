"""Compare the inference runs with different sampling seeds (plan C1–C4; post-hoc, test questions).

  python3 code/scripts/compare_seeds.py                 # uses every run of runs/test_*{,_seed1,_seed2} that has probes

C1  Accuracy of each run, how many questions change their final answer between runs, and whether questions that
    reasoning fixed or broke in the first run are fixed or broken again in the second.
C2  How much of the "pick the better of first look / full reasoning" headroom is plain sampling luck: the same kind
    of upper bound between two full-reasoning runs.
C3  The frozen methods (parameters unchanged) applied to every run.
C4  Agreement between runs as a signal: accuracy where the runs agree vs disagree; majority vote over the runs.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from egee import evaluate as EV  # noqa: E402
from egee import policies as P  # noqa: E402
from egee.io import read_jsonl  # noqa: E402
from egee.signals import build_policy_items  # noqa: E402
from eval_frozen import evaluate, mcnemar_exact  # noqa: E402

MODELS = [("8B", "runs/test_8b_nf4", "code/configs/frozen_8b.json"),
          ("2B", "runs/test_2b", "code/configs/frozen_2b.json")]
SUFFIXES = [("", "種子 0"), ("_seed1", "種子 1"), ("_seed2", "種子 2")]
NAMES = {"B0_always_think": "推理完", "B1_no_think": "不推理", "B3_budget": "推理上限", "B4_s2f": "S2F",
         "B5_deer": "DEER", "B6_relay1": "定期檢查", "B7_va_gate": "開頭判斷", "B8_hybrid": "開頭判斷＋DEER",
         "EGEE": "我們的方法", "EGEE_zero_tune": "我們的方法（少調參版）"}
B, ALPHA = 2000, 0.10


def p_txt(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def ci_diff(a, b):
    d = np.asarray(b, float) - np.asarray(a, float)
    lo, hi = EV.bootstrap_ci(lambda idx: float(d[idx].mean()), len(d), B, ALPHA)
    return f"{100 * d.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def load(root, run_dir, frozen):
    if not os.path.exists(os.path.join(root, run_dir, "probes.jsonl")):
        return None
    items = [it for it in read_jsonl(os.path.join(root, run_dir, "items.jsonl")) if it.get("in_pilot")]
    pol = build_policy_items(items, read_jsonl(os.path.join(root, run_dir, "trajectories.jsonl")),
                             read_jsonl(os.path.join(root, run_dir, "probes.jsonl")),
                             frozen.get("evidence_smoothing_eps", 0.01))
    return {it["id"]: it for it in pol}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "..", ".."))
    ap.add_argument("--out", default="runs/analysis/seeds.md")
    a = ap.parse_args()
    md = ["# 換種子重跑推理的比較", "",
          "由 `code/scripts/compare_seeds.py` 產生。同樣 594 題、同樣設定，只換推理時的隨機種子。"
          "差值是百分點，90% bootstrap CI，p 是精確 McNemar 檢定。", ""]
    res = {}
    for model, base, fz in MODELS:
        frozen = json.load(open(os.path.join(a.root, fz)))
        runs = [(lab, load(a.root, base + suf, frozen)) for suf, lab in SUFFIXES]
        runs = [(lab, r) for lab, r in runs if r]
        if len(runs) < 2:
            md += [f"## {model}", "", f"只有 {len(runs)} 次推理有完整結果，還不能比較。", ""]
            continue
        ids = sorted(set.intersection(*[set(r) for _, r in runs]))
        labs = [lab for lab, _ in runs]
        first = {lab: np.array([P.top(r[i]["ckpts"][0]["piV"])[0] == r[i]["answer"] for i in ids]) for lab, r in runs}
        endA = {lab: [P.top(P.end_ckpt(r[i])["piV"])[0] for i in ids] for lab, r in runs}
        ans = [runs[0][1][i]["answer"] for i in ids]
        end = {lab: np.array([x == y for x, y in zip(endA[lab], ans)]) for lab in labs}
        ntok = {lab: np.array([r[i]["n_cot"] for i in ids], float) for lab, r in runs}
        out = {"n": len(ids), "runs": labs}
        md += [f"## {model}（{len(ids)} 題，{len(runs)} 次推理）", "", "### 每次推理", "",
               "| 推理 | 第一眼 | 推理完 | 平均推理 token | 推理改對／改錯 |", "|---|---|---|---|---|"]
        for lab in labs:
            g = int((~first[lab] & end[lab]).sum())
            h = int((first[lab] & ~end[lab]).sum())
            md.append(f"| {lab} | {100 * first[lab].mean():.1f} | {100 * end[lab].mean():.1f} | "
                      f"{ntok[lab].mean():.0f} | {g}／{h} |")
        same_first = np.mean([P.top(runs[0][1][i]["ckpts"][0]["piV"])[0] == P.top(runs[1][1][i]["ckpts"][0]["piV"])[0]
                              for i in ids])
        md += ["", f"檢查：第一眼不經過抽樣，兩次應該一樣；實際一致 {100 * same_first:.1f}%。", ""]
        out["first_look_identical"] = float(same_first)

        md += ["### C1 兩次推理之間差多少", "",
               "| 比較 | 推理完的準確率差 | p | 最後答案不同的題數 | 第一次改對的題，這次也改對 | 第一次改錯的題，這次也改錯 |",
               "|---|---|---|---|---|---|"]
        out["pairs"] = {}
        for (l1, l2) in itertools.combinations(labs, 2):
            p, g, h = mcnemar_exact(list(end[l1]), list(end[l2]))
            diff = sum(x != y for x, y in zip(endA[l1], endA[l2]))
            fix1 = ~first[l1] & end[l1]
            brk1 = first[l1] & ~end[l1]
            fix_again = int((fix1 & end[l2]).sum())
            brk_again = int((brk1 & ~end[l2]).sum())
            md.append(f"| {l1} vs {l2} | {ci_diff(end[l1], end[l2])} | {p_txt(p)} | {diff}（{100 * diff / len(ids):.1f}%） | "
                      f"{fix_again}／{int(fix1.sum())} | {brk_again}／{int(brk1.sum())} |")
            out["pairs"][f"{l1}|{l2}"] = {"answers_differ": diff, "fixed_again": [fix_again, int(fix1.sum())],
                                          "broken_again": [brk_again, int(brk1.sum())]}
        md += ["", "「第一次改對的題，這次也改對」如果遠低於 100%，代表改對多半是運氣；改錯也一樣。", ""]

        # C2
        l0, l1 = labs[0], labs[1]
        up_fe = first[l0] | end[l0]
        up_ee = end[l0] | end[l1]
        md += ["### C2 每題挑對的上限有多少是運氣", "",
               "| 上限 | 準確率 | 比推理完（第一次）多 |", "|---|---|---|",
               f"| 第一眼或推理完（同一次） | {100 * up_fe.mean():.1f} | {ci_diff(end[l0], up_fe)} |",
               f"| 兩次推理完挑對的 | {100 * up_ee.mean():.1f} | {ci_diff(end[l0], up_ee)} |",
               f"| 兩次推理完或第一眼 | {100 * (up_ee | first[l0]).mean():.1f} | {ci_diff(end[l0], up_ee | first[l0])} |"]
        if len(labs) >= 3:
            up3 = end[labs[0]] | end[labs[1]] | end[labs[2]]
            md.append(f"| 三次推理完挑對的 | {100 * up3.mean():.1f} | {ci_diff(end[l0], up3)} |")
        md += ["", "如果「兩次推理完挑對」和「第一眼或推理完」差不多大，第一眼和推理完之間的 6 分空間，"
               "大部分就是重抽一次推理也會有的運氣。", ""]
        out["upper"] = {"first_or_end": float(up_fe.mean()), "end_or_end": float(up_ee.mean()),
                        "end_acc": float(end[l0].mean())}

        # C4
        agree = np.array([x == y for x, y in zip(endA[l0], endA[l1])])
        fa = np.array([P.top(runs[0][1][i]["ckpts"][0]["piV"])[0] == x for i, x in zip(ids, endA[l0])])
        md += ["### C4 答案一致當訊號", "",
               "| 分組 | 題數 | 推理完（第一次）準確率 |", "|---|---|---|",
               f"| 兩次推理完答案相同 | {int(agree.sum())} | {100 * end[l0][agree].mean():.1f} |",
               f"| 兩次推理完答案不同 | {int((~agree).sum())} | {f'{100 * end[l0][~agree].mean():.1f}' if (~agree).any() else '—'} |",
               f"| 第一眼和推理完相同（不用多推理一次） | {int(fa.sum())} | {100 * end[l0][fa].mean():.1f} |",
               f"| 第一眼和推理完不同 | {int((~fa).sum())} | {100 * end[l0][~fa].mean():.1f} |"]
        out["agree"] = {"runs_agree_n": int(agree.sum()), "runs_agree_acc": float(end[l0][agree].mean()),
                        "first_end_agree_n": int(fa.sum()), "first_end_agree_acc": float(end[l0][fa].mean())}
        if len(labs) >= 3:
            maj = []
            for k, i in enumerate(ids):
                votes = [endA[lab][k] for lab in labs]
                best = max(set(votes), key=lambda v: (votes.count(v), v == endA[labs[0]][k]))
                maj.append(best == ans[k])
            maj = np.array(maj)
            p, g, h = mcnemar_exact(list(end[l0]), list(maj))
            md += ["", f"三次推理多數決：{100 * maj.mean():.1f}%，比單次推理完 {ci_diff(end[l0], maj)}，p = {p_txt(p)}；"
                   f"花三倍的推理。第一眼（不推理）是 {100 * first[l0].mean():.1f}%。"]
            out["majority3"] = float(maj.mean())
        md.append("")

        # C3
        md += ["### C3 凍結的方法套到每次推理（參數不改）", "",
               "| 方法 | " + " | ".join(f"{lab} 準確率 @ token" for lab in labs) + " | " +
               " | ".join(f"{lab} 和推理完比（p）" for lab in labs) + " |",
               "|---|" + "---|" * (2 * len(labs))]
        per = {lab: evaluate([r[i] for i in ids], frozen["ops"]) for lab, r in runs}
        out["methods"] = {}
        for k, nm in NAMES.items():
            if (k, "OP1") not in per[labs[0]]:
                continue
            cells, cmp = [], []
            for lab in labs:
                r = per[lab][(k, "OP1")]
                cells.append(f"{100 * r['acc']:.1f} @ {r['tokens']:.0f}")
                if k == "B0_always_think":
                    cmp.append("—")
                else:
                    f0 = per[lab][("B0_always_think", "OP1")]
                    p, g, h = mcnemar_exact(list(f0["correct"]), list(r["correct"]))
                    cmp.append(f"{100 * (r['acc'] - f0['acc']):+.1f}（{p_txt(p)}）")
                out["methods"].setdefault(nm, {})[lab] = {"acc": r["acc"], "tokens": r["tokens"]}
            md.append(f"| {nm} | " + " | ".join(cells) + " | " + " | ".join(cmp) + " |")
        md.append("")
        res[model] = out
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(md) + "\n")
    with open(a.out.replace(".md", ".json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
