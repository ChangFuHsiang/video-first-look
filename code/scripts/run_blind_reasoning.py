"""Reasoning without the video (plan, 2026-12-18; post-hoc, test questions).

  python scripts/run_blind_reasoning.py --config configs/test_8b.json --out ../runs/blind_reasoning/test_8b.jsonl

The thinking model gets only the question and options, reasons with the same sampling settings and seed as the
main runs, and its answer is read out at the end of the reasoning in two ways:
  end_noV   the same no-video prompt (what reasoning alone reaches)
  end_V     the video is put back in front of the same reasoning text (does seeing the video after a blind
            reasoning change the answer?)
Compared with the stored runs this separates what reasoning adds by recalling knowledge from what it adds by
looking at the video: no video + no reasoning (stored), no video + reasoning (here), video + no reasoning (stored
first look), video + reasoning (stored). Resumable per id.
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from egee.io import append_jsonl, load_config, read_jsonl  # noqa: E402
from egee.prompts import option_letters  # noqa: E402
from egee.signals import parse_answer  # noqa: E402
from egee.video import sample_frames  # noqa: E402


@torch.no_grad()
def blind_generate(r, item, gen_cfg, seed, max_new_tokens):
    torch.manual_seed(seed)
    enc = r.encode(r.prompt_text(item, False))
    L = enc["input_ids"].shape[1]
    t0 = time.time()
    out = r.model.generate(**enc, do_sample=True, temperature=gen_cfg["temperature"], top_p=gen_cfg["top_p"],
                           top_k=gen_cfg["top_k"], max_new_tokens=max_new_tokens)
    dt = time.time() - t0
    new = out[0, L:].tolist()
    if r.end_think_id is not None and r.end_think_id in new:
        k = new.index(r.end_think_id)
        cot, ans, finished = new[:k], new[k + 1:], True
    else:
        cot, ans, finished = new, [], False
    return {"cot_token_ids": cot, "answer_text": r.tok.decode(ans, skip_special_tokens=True),
            "n_cot_tokens": len(cot), "truncated": not finished, "t_generate": dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=0, help="override, for a smoke test only")
    ap.add_argument("--device", default="cuda", help="cpu only for a smoke test (non-quantized models)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    items = [it for it in read_jsonl(os.path.join(cfg["out_dir"], "items.jsonl"))
             if it["split"] == cfg["pilot"] and it.get("video_path")]
    done = {r["id"] for r in read_jsonl(a.out)} if os.path.exists(a.out) else set()
    todo = [it for it in items if it["id"] not in done][: a.limit or None]
    if not todo:
        return print("nothing to do")

    from egee.runner import Runner
    quant = cfg.get("quantization") if a.device == "cuda" else None
    r = Runner(cfg["model"], "float32" if a.device == "cpu" else cfg["dtype"], cfg["attn_implementation"],
               device=a.device, quant=quant)
    gen, suffix = cfg["generation"], cfg["probe"]["suffix"]
    for i, it in enumerate(todo):
        rec = blind_generate(r, it, gen, cfg["seed"], a.max_new_tokens or gen["max_new_tokens"])
        cot = rec["cot_token_ids"]
        logp, mass = r.probe_once(it, suffix, with_video=False, cot_ids=cot)
        rec["end_noV"] = {"logp": logp, "mass": mass}
        frames, meta = sample_frames(it["video_path"], cfg["video"]["nframes"], cfg["video"]["max_pixels"],
                                     it.get("start"), it.get("end"))
        try:
            logp, mass = r.probe_once(it, suffix, frames, meta, with_video=True, cot_ids=cot)
            rec["end_V"] = {"logp": logp, "mass": mass}
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rec["end_V"] = None
        rec.update(id=it["id"], benchmark=it["benchmark"], answer=it["answer"], model=cfg["model"],
                   seed=cfg["seed"], parsed_answer=parse_answer(rec["answer_text"], option_letters(it)))
        append_jsonl(a.out, rec)
        topN = max(rec["end_noV"]["logp"], key=rec["end_noV"]["logp"].get)
        topV = max(rec["end_V"]["logp"], key=rec["end_V"]["logp"].get) if rec["end_V"] else "?"
        print(f"[{i + 1}/{len(todo)}] {it['id']} cot={rec['n_cot_tokens']} trunc={rec['truncated']} "
              f"t={rec['t_generate']:.0f}s noV:{topN}{'+' if topN == it['answer'] else '-'} "
              f"V:{topV}{'+' if topV == it['answer'] else '-'}", flush=True)


if __name__ == "__main__":
    main()
