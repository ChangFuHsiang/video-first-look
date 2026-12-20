"""Analysis of the GPU runs queued on 2026-12-18 (post-hoc, test questions). Uses whatever result files exist.

  python3 code/scripts/analyze_gpu_extra.py

1. Frame controls (runs/frame_controls/test_*.jsonl): first-look accuracy with the frames shuffled, reversed, or
   reduced to 8 or 2, against the original 32; overall, by dataset and for each MVBench task.
2. Reasoning without the video (runs/blind_reasoning/test_*.jsonl): the four combinations of
   {video, no video} x {reasoning, no reasoning}, plus putting the video back after a blind reasoning.
"""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from egee import evaluate as EV  # noqa: E402
from egee import policies as P  # noqa: E402
from egee.io import read_jsonl  # noqa: E402
from egee.signals import build_policy_items, probs  # noqa: E402

MODELS = [("8B", "runs/test_8b_nf4", "test_8b"), ("2B", "runs/test_2b", "test_2b")]
VAR_NAMES = {"orig32": "原本 32 幀", "shuffle32": "32 幀打亂順序", "reverse32": "32 幀倒著放", "n8": "只給 8 幀",
             "n2": "只給 2 幀"}
B, ALPHA = 2000, 0.10


def mcnemar(a, b):
    """Exact two-sided McNemar on paired booleans; returns p, (#only b right), (#only a right)."""
    g = sum(1 for x, y in zip(a, b) if y and not x)
    h = sum(1 for x, y in zip(a, b) if x and not y)
    n = g + h
    if n == 0:
        return 1.0, g, h
    k = min(g, h)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), g, h


def p_txt(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def top(logp):
    return max(logp, key=logp.get)


def paired_cell(base, new):
    base, new = np.asarray(base, bool), np.asarray(new, bool)
    d = new.astype(float) - base.astype(float)
    lo, hi = EV.bootstrap_ci(lambda idx: float(d[idx].mean()), len(d), B, ALPHA)
    p, g, h = mcnemar(base, new)
    return f"{100 * d.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]", f"{g}／{h}", p_txt(p)


def stored(run_dir):
    items = [it for it in read_jsonl(os.path.join(run_dir, "items.jsonl")) if it.get("in_pilot")]
    pol = build_policy_items(items, read_jsonl(os.path.join(run_dir, "trajectories.jsonl")),
                             read_jsonl(os.path.join(run_dir, "probes.jsonl")), 0.01)
    return {it["id"]: it for it in pol}


def frame_controls(model, run_dir, tag, st):
    path = f"runs/frame_controls/{tag}.jsonl"
    rows = [r for r in read_jsonl(path) if "error" not in r]
    if not rows:
        return [f"（{model}：還沒有 `{path}`）", ""], None
    by = defaultdict(dict)
    for r in rows:
        by[r["id"]][r["variant"]] = r
    variants = [v for v in VAR_NAMES if any(v in d for d in by.values())]
    ids = [i for i, d in by.items() if all(v in d for v in variants) and i in st]
    L = [f"{len(ids)} 題五種輸入都跑完。", ""]
    # setup check: orig32 should reproduce the stored first look
    if "orig32" in variants:
        same = np.mean([top(by[i]["orig32"]["logp"]) == P.top(st[i]["ckpts"][0]["piV"])[0] for i in ids])
        diff = np.mean([max(abs(math.exp(by[i]["orig32"]["logp"][k]) - st[i]["ckpts"][0]["piV"][k])
                            for k in st[i]["ckpts"][0]["piV"]) for i in ids])
        L += [f"檢查：原本 32 幀這次重讀的答案和主實驗的第一眼一致 {100 * same:.1f}%，"
              f"機率平均最大差 {diff:.4f}。", ""]
    ok = {v: {i: top(by[i][v]["logp"]) == by[i][v]["answer"] for i in ids} for v in variants}
    agree = {v: {i: top(by[i][v]["logp"]) == top(by[i]["orig32"]["logp"]) for i in ids} for v in variants}
    out = {"n": len(ids), "acc": {}, "by_bench": {}, "by_task": {}}
    L += ["| 輸入 | 準確率 | 和原本 32 幀比 | 只有它對／只有原本對 | p | 答案和原本相同 |", "|---|---|---|---|---|---|"]
    for v in variants:
        a = [ok[v][i] for i in ids]
        cells = ("—", "—", "—") if v == "orig32" else paired_cell([ok["orig32"][i] for i in ids], a)
        L.append(f"| {VAR_NAMES[v]} | {100 * np.mean(a):.1f} | {cells[0]} | {cells[1]} | {cells[2]} | "
                 f"{100 * np.mean([agree[v][i] for i in ids]):.1f}% |")
        out["acc"][v] = float(np.mean(a))
    L += ["", "| 輸入 | MMVU | MVBench |", "|---|---|---|"]
    for v in variants:
        cells = []
        for bench in ("mmvu", "mvbench"):
            sub = [i for i in ids if by[i][v]["benchmark"] == bench]
            cells.append(f"{100 * np.mean([ok[v][i] for i in sub]):.1f}")
            out["by_bench"].setdefault(v, {})[bench] = float(np.mean([ok[v][i] for i in sub]))
        L.append(f"| {VAR_NAMES[v]} | " + " | ".join(cells) + " |")
    tasks = sorted({st[i]["task_type"] for i in ids if st[i]["benchmark"] == "mvbench"})
    L += ["", "MVBench 各任務（每任務約 21 題，只看方向）：", "",
          "| 任務 | 題數 | " + " | ".join(VAR_NAMES[v] for v in variants) + " | 不給影片 |",
          "|---|---|" + "---|" * (len(variants) + 1)]
    for t in tasks:
        sub = [i for i in ids if st[i]["task_type"] == t]
        pr = np.mean([P.top(st[i]["prior"])[0] == st[i]["answer"] for i in sub])
        L.append(f"| {t} | {len(sub)} | " + " | ".join(f"{100 * np.mean([ok[v][i] for i in sub]):.0f}"
                                                        for v in variants) + f" | {100 * pr:.0f} |")
        out["by_task"][t] = {v: float(np.mean([ok[v][i] for i in sub])) for v in variants}
    return L, out


def blind(model, run_dir, tag, st):
    path = f"runs/blind_reasoning/{tag}.jsonl"
    rows = {r["id"]: r for r in read_jsonl(path)}
    ids = [i for i in rows if i in st]
    if not ids:
        return [f"（{model}：還沒有 `{path}`）", ""], None
    it = {i: st[i] for i in ids}
    c = {
        "prior": {i: P.top(it[i]["prior"])[0] == it[i]["answer"] for i in ids},
        "blindR": {i: top(rows[i]["end_noV"]["logp"]) == it[i]["answer"] for i in ids},
        "first": {i: P.top(it[i]["ckpts"][0]["piV"])[0] == it[i]["answer"] for i in ids},
        "full": {i: P.top(P.end_ckpt(it[i])["piV"])[0] == it[i]["answer"] for i in ids},
        "blindR_V": {i: rows[i]["end_V"] is not None and top(rows[i]["end_V"]["logp"]) == it[i]["answer"]
                     for i in ids},
    }
    names = {"prior": "不給影片、不推理", "blindR": "不給影片、推理", "first": "給影片、不推理（第一眼）",
             "full": "給影片、推理（推理完）", "blindR_V": "不給影片推理完，最後才把影片放回去"}
    n_blind = np.mean([rows[i]["n_cot_tokens"] for i in ids])
    n_full = np.mean([it[i]["n_cot"] for i in ids])
    trunc = np.mean([rows[i]["truncated"] for i in ids])
    L = [f"{len(ids)} 題。不給影片時推理平均 {n_blind:.0f} token（給影片時 {n_full:.0f}），"
         f"{100 * trunc:.1f}% 寫到上限被截斷。", "",
         "| 條件 | 全部 | MMVU | MVBench |", "|---|---|---|---|"]
    out = {"n": len(ids), "acc": {}, "tokens_blind": float(n_blind), "tokens_full": float(n_full)}
    for k, nm in names.items():
        cells = []
        for sub in (ids, [i for i in ids if it[i]["benchmark"] == "mmvu"],
                    [i for i in ids if it[i]["benchmark"] == "mvbench"]):
            cells.append(f"{100 * np.mean([c[k][i] for i in sub]):.1f}")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
        out["acc"][k] = float(np.mean([c[k][i] for i in ids]))
    L += ["", "| 比較 | 範圍 | 差（90% CI） | 改對／改錯 | p |", "|---|---|---|---|---|"]
    comps = [("推理的效果（沒有影片時）", "prior", "blindR"), ("推理的效果（有影片時）", "first", "full"),
             ("影片的效果（不推理時）", "prior", "first"), ("影片的效果（推理後）", "blindR", "full"),
             ("推理完才把影片放回去", "blindR", "blindR_V")]
    for nm, a, b in comps:
        for bname, sub in (("全部", ids), ("MMVU", [i for i in ids if it[i]["benchmark"] == "mmvu"]),
                           ("MVBench", [i for i in ids if it[i]["benchmark"] == "mvbench"])):
            cell = paired_cell([c[a][i] for i in sub], [c[b][i] for i in sub])
            L.append(f"| {nm} | {bname} | {cell[0]} | {cell[1]} | {cell[2]} |")
    # interaction: does reasoning help more with or without the video? per-question difference of differences
    d = np.array([(c["full"][i] - c["first"][i]) - (c["blindR"][i] - c["prior"][i]) for i in ids], float)
    lo, hi = EV.bootstrap_ci(lambda idx: float(d[idx].mean()), len(d), B, ALPHA)
    L += ["", f"推理效果「有影片」減「沒影片」：{100 * d.mean():+.1f} 分，90% CI [{100 * lo:+.1f}, {100 * hi:+.1f}]。"]
    out["interaction"] = [float(d.mean()), lo, hi]
    same = np.mean([top(rows[i]["end_noV"]["logp"]) == P.top(P.end_ckpt(it[i])["piV"])[0] for i in ids])
    L.append(f"不給影片推理後的答案和給影片推理完的答案相同：{100 * same:.1f}%。")
    return L, out


def main():
    md = ["# GPU 補充實驗（2026-12-18 排程）", "",
          "由 `code/scripts/analyze_gpu_extra.py` 產生，看到測試結果後才加的事後實驗。"
          "差值是百分點，90% bootstrap CI（以題為單位重抽 2000 次），p 是精確 McNemar 檢定。", ""]
    res = {}
    for model, run_dir, tag in MODELS:
        st = stored(run_dir)
        l1, o1 = frame_controls(model, run_dir, tag, st)
        l2, o2 = blind(model, run_dir, tag, st)
        res[model] = {"frame_controls": o1, "blind_reasoning": o2}
        md += [f"## {model}", "", "### 第一眼用到了影片的什麼（打亂、倒放、減少畫面）", "", *l1, "",
               "### 不給影片的推理", "", *l2, ""]
    os.makedirs("runs/analysis", exist_ok=True)
    with open("runs/analysis/gpu_extra.md", "w") as f:
        f.write("\n".join(md) + "\n")
    with open("runs/analysis/gpu_extra.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
