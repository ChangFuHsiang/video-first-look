"""What in the video does the first look use? (plan, 2026-12-18; post-hoc, test questions)

  python scripts/run_frame_controls.py --config configs/test_8b.json --out ../runs/frame_controls/test_8b.jsonl

For each test question the video is decoded once and the answer is read right away without thinking (same
suffix as the first-look probe), under five inputs:
  orig32     32 uniform frames, as in the main runs (should reproduce the stored first look: a setup check)
  shuffle32  the same 32 frames in a random order (seed 0); the frame timestamps stay in order, so only the
             content order is broken
  reverse32  the same 32 frames back to front
  n8         8 uniform frames
  n2         2 uniform frames (about one moment of the video)
If shuffled or reversed frames give the same answers, the first look does not use the order of events; if 2 frames
are nearly as good as 32, most questions are answerable from a single moment. Resumable per (id, variant).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from egee.io import append_jsonl, load_config, read_jsonl  # noqa: E402
from egee.probe import letter_token_ids, readout  # noqa: E402
from egee.prompts import option_letters  # noqa: E402
from run_frames import decode_all, pick  # noqa: E402

VARIANTS = ["orig32", "shuffle32", "reverse32", "n8", "n2"]


def make(decoded, fps, th, tw, item, variant):
    s, e = item.get("start"), item.get("end")
    if variant in ("orig32", "shuffle32", "reverse32"):
        frames, meta = pick(decoded, fps, th, tw, 32, s, e)
        if variant == "shuffle32":
            frames = frames[np.random.default_rng(0).permutation(len(frames))]
        elif variant == "reverse32":
            frames = frames[::-1].copy()
        return frames, meta
    return pick(decoded, fps, th, tw, int(variant[1:]), s, e)


@torch.no_grad()
def first_look(r, item, suffix, frames, meta):
    letter_ids = letter_token_ids(r.tok, option_letters(item))
    enc = r.encode(r.prompt_text(item, True), frames, meta)
    tail = torch.tensor([r.tok.encode(suffix, add_special_tokens=False)], device=r.device,
                        dtype=enc["input_ids"].dtype)
    ids = torch.cat([enc["input_ids"], tail], dim=1)
    extra = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
    t0 = time.time()
    out = r.model(input_ids=ids, logits_to_keep=1, **extra)
    lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1).cpu().numpy()
    logp, mass = readout(lp, letter_ids)
    return {"logp": logp, "mass": mass, "n_visual_tokens": int((enc["input_ids"] == r.model.config.video_token_id).sum()),
            "t_forward": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda", help="cpu only for a smoke test (non-quantized models)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    items = [it for it in read_jsonl(os.path.join(cfg["out_dir"], "items.jsonl"))
             if it["split"] == cfg["pilot"] and it.get("video_path")]
    done = {(r["id"], r["variant"]) for r in read_jsonl(a.out) if "error" not in r} if os.path.exists(a.out) else set()
    todo = [it for it in items if any((it["id"], v) not in done for v in a.variants)][: a.limit or None]
    if not todo:
        return print("nothing to do")

    from egee.runner import Runner
    quant = cfg.get("quantization") if a.device == "cuda" else None
    r = Runner(cfg["model"], "float32" if a.device == "cpu" else cfg["dtype"], cfg["attn_implementation"],
               device=a.device, quant=quant)
    suffix, max_pixels = cfg["probe"]["suffix"], cfg["video"]["max_pixels"]
    for i, it in enumerate(todo):
        t0 = time.time()
        decoded, fps, th, tw = decode_all(it["video_path"], max_pixels)
        t_dec = time.time() - t0
        msg = []
        for v in a.variants:
            if (it["id"], v) in done:
                continue
            frames, meta = make(decoded, fps, th, tw, it, v)
            try:
                rec = first_look(r, it, suffix, frames, meta)
                top = max(rec["logp"], key=rec["logp"].get)
                msg.append(f"{v}:{top}{'+' if top == it['answer'] else '-'}")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rec = {"error": "oom"}
                msg.append(f"{v}:OOM")
            rec.update(id=it["id"], benchmark=it["benchmark"], answer=it["answer"], variant=v,
                       t_decode_video=t_dec, model=cfg["model"])
            append_jsonl(a.out, rec)
        del decoded
        print(f"[{i + 1}/{len(todo)}] {it['id']} decode={t_dec:.1f}s " + " ".join(msg), flush=True)


if __name__ == "__main__":
    main()
