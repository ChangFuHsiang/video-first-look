"""Analyse the more-frames-vs-more-thinking run (exploratory, tuning questions only).

  python scripts/analyze_frames.py --readouts ../runs/frames_8b/readouts.jsonl --dev-run ../runs/dev_8b_nf4 \
      --out ../runs/frames_8b/report.md

Compares, on the same questions:
  * 32 frames, answer right away (no thinking)
  * 64 frames, answer right away (no thinking)
  * 32 frames, think to the end (the dev run's trajectories)
and the two "only when unsure" versions: first look with 32 frames; if its confidence is below a threshold,
either look again with 64 frames or think to the end. Times are model time on the GPU: one forward pass for
a readout, model.generate (prefill + all generated tokens) for thinking. Video decoding is the same for all.
"""
import argparse
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from egee import evaluate as EV  # noqa: E402
from egee import policies as P  # noqa: E402
from egee.io import read_jsonl  # noqa: E402
from egee.signals import build_policy_items  # noqa: E402


def mcnemar(ref, row):
    gain = int(sum(bool((not a) and b) for a, b in zip(ref, row)))
    harm = int(sum(bool(a and (not b)) for a, b in zip(ref, row)))
    n = gain + harm
    if n == 0:
        return 1.0, gain, harm
    k = min(gain, harm)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), gain, harm


def top(logp):
    a = max(logp, key=logp.get)
    return a, math.exp(logp[a])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readouts", required=True)
    ap.add_argument("--dev-run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    items = [i for i in read_jsonl(os.path.join(a.dev_run, "items.jsonl")) if i.get("in_pilot")]
    trajs = read_jsonl(os.path.join(a.dev_run, "trajectories.jsonl"))
    pol = {it["id"]: it for it in build_policy_items(items, trajs, read_jsonl(os.path.join(a.dev_run, "probes.jsonl")))}
    tgen = {t["id"]: t["t_generate"] for t in trajs}
    ro = {}
    for r in read_jsonl(a.readouts):
        if "error" not in r:
            ro[(r["id"], r["nframes"])] = r
    ids = [i for i in pol if (i, 32) in ro and (i, 64) in ro]
    n = len(ids)

    rows = []
    for i in ids:
        it = pol[i]
        a32, c32 = top(ro[(i, 32)]["logp"])
        a64, c64 = top(ro[(i, 64)]["logp"])
        athink = P.top(P.end_ckpt(it)["piV"])[0]
        rows.append({"id": i, "bench": it["benchmark"], "ans": it["answer"],
                     "ok32": a32 == it["answer"], "ok64": a64 == it["answer"], "okT": athink == it["answer"],
                     "a32": a32, "a64": a64, "c32": c32, "c64": c64, "tok": it["n_cot"],
                     "f32": ro[(i, 32)]["t_forward"], "f64": ro[(i, 64)]["t_forward"], "gen": tgen[i],
                     "e32": ro[(i, 32)]["t_encode"], "e64": ro[(i, 64)]["t_encode"],
                     "dec": ro[(i, 32)]["t_decode_video"],
                     "v32": ro[(i, 32)]["n_visual_tokens"], "v64": ro[(i, 64)]["n_visual_tokens"]})

    def acc(key, sub=None):
        s = rows if sub is None else [r for r in rows if r["bench"] == sub]
        return 100 * sum(r[key] for r in s) / len(s) if s else float("nan")

    L = ["# More frames vs more thinking (8B, tuning questions, exploratory)", "",
         f"questions: {n}; visual tokens median 32 frames {st.median(r['v32'] for r in rows):.0f}, "
         f"64 frames {st.median(r['v64'] for r in rows):.0f}", "",
         "## Accuracy and model time", "",
         "| setting | all | mmvu | mvbench | mean model time (s) | median (s) |", "|---|---|---|---|---|---|"]
    for name, key, tkey in (("32 frames, no thinking", "ok32", "f32"), ("64 frames, no thinking", "ok64", "f64"),
                            ("32 frames, think to the end", "okT", "gen")):
        L.append(f"| {name} | {acc(key):.1f}% | {acc(key, 'mmvu'):.1f}% | {acc(key, 'mvbench'):.1f}% | "
                 f"{st.mean(r[tkey] for r in rows):.2f} | {st.median(r[tkey] for r in rows):.2f} |")
    L += ["", f"CPU preprocessing per readout (mean): 32 frames {st.mean(r['e32'] for r in rows):.2f}s, "
          f"64 frames {st.mean(r['e64'] for r in rows):.2f}s; video decoding (shared) {st.mean(r['dec'] for r in rows):.2f}s", ""]

    L += ["## Paired comparisons", "", "| row vs reference | diff | only row right / only reference right | p |",
          "|---|---|---|---|"]
    for name, row, ref in (("64 frames no thinking vs 32 frames thinking", "ok64", "okT"),
                           ("64 frames no thinking vs 32 frames no thinking", "ok64", "ok32"),
                           ("32 frames thinking vs 32 frames no thinking", "okT", "ok32")):
        p, g, h = mcnemar([r[ref] for r in rows], [r[row] for r in rows])
        L.append(f"| {name} | {acc(row) - acc(ref):+.1f}pt | {g} / {h} | {p:.3f} |")
    ch = [r for r in rows if r["a64"] != r["a32"]]
    L += ["", f"64 frames changed the answer on {len(ch)} questions: wrong->right {sum((not r['ok32']) and r['ok64'] for r in ch)}, "
          f"right->wrong {sum(r['ok32'] and (not r['ok64']) for r in ch)}, wrong->wrong {sum((not r['ok32']) and (not r['ok64']) for r in ch)}", ""]

    L += ["## Only when unsure: first look with 32 frames; below the threshold, look again or think", "",
          "| threshold | unsure questions | look again with 64 frames: acc / mean time | think to the end: acc / mean time / tokens | "
          "only look-again right / only think right | p |", "|---|---|---|---|---|---|"]
    for tau in (0.8, 0.9, 0.95, 1.01):
        unsure = [r["c32"] < tau for r in rows]
        look = [r["ok64"] if u else r["ok32"] for r, u in zip(rows, unsure)]
        think = [r["okT"] if u else r["ok32"] for r, u in zip(rows, unsure)]
        t_look = st.mean(r["f32"] + (r["f64"] if u else 0) for r, u in zip(rows, unsure))
        t_think = st.mean(r["f32"] + (r["gen"] if u else 0) for r, u in zip(rows, unsure))
        tok = st.mean(r["tok"] if u else 0 for r, u in zip(rows, unsure))
        p, g, h = mcnemar(think, look)
        lab = "always (no first-look gate)" if tau > 1 else f"{tau:.2f}"
        L.append(f"| {lab} | {sum(unsure)} | {100 * sum(look) / n:.1f}% / {t_look:.2f}s | "
                 f"{100 * sum(think) / n:.1f}% / {t_think:.2f}s / {tok:.0f} | {g} / {h} | {p:.3f} |")

    conf_ok = [r["ok64"] for r in rows]
    L += ["", f"confidence-correctness AUROC: 32 frames {EV.auroc([r['c32'] for r in rows], [r['ok32'] for r in rows]):.3f}, "
          f"64 frames {EV.auroc([r['c64'] for r in rows], conf_ok):.3f}"]
    with open(a.out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
