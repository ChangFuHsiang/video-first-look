"""More frames instead of more thinking (2026-12-14, exploratory, tuning questions only).

  python scripts/run_frames.py --config configs/dev_8b.json --frames 32 64 --out ../runs/frames_8b/readouts.jsonl

For each tuning question: decode the video once, take 32 and 64 frames exactly as the pipeline does (uniform,
same per-frame pixel cap, so more frames means more visual tokens, not smaller frames), and read the answer
right away without thinking, with the same suffix as the first-look probe. Records the letter distribution,
the visual-token count and timings (video decode, preprocessing, model forward). Resumable per (id, frames).
The 32-frame readout should reproduce the stored first look of the dev run, which checks the setup.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from egee.io import append_jsonl, load_config, read_jsonl  # noqa: E402
from egee.probe import letter_token_ids, readout  # noqa: E402
from egee.prompts import option_letters  # noqa: E402
from egee.video import _target_size, uniform_indices  # noqa: E402


def decode_all(path, max_pixels):
    """Same decoding and resizing as egee.video.sample_frames, done once per video."""
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 25.0)
        decoded, th, tw = [], None, None
        for frame in container.decode(stream):
            if th is None:
                th, tw = _target_size(frame.height, frame.width, max_pixels)
            decoded.append(frame.to_image().resize((tw, th)))
    if not decoded:
        raise RuntimeError(f"no frames decoded from {path}")
    return decoded, fps, th, tw


def pick(decoded, fps, th, tw, nframes, start=None, end=None):
    """Same frame choice and metadata as egee.video.sample_frames."""
    total = len(decoded)
    lo = int(start * fps) if start is not None else 0
    hi = int(end * fps) if end is not None else total - 1
    idx = uniform_indices(total, nframes, lo, hi)
    frames = np.stack([np.asarray(decoded[i]) for i in idx]).astype(np.uint8)
    meta = {"fps": fps, "total_num_frames": total, "frames_indices": idx,
            "duration": total / fps, "height": int(th), "width": int(tw)}
    return frames, meta


@torch.no_grad()
def first_look(r, item, suffix, frames, meta):
    """Uncached readout right after <think> opens (as Runner.probe_once), with timings."""
    letter_ids = letter_token_ids(r.tok, option_letters(item))
    t0 = time.time()
    enc = r.encode(r.prompt_text(item, True), frames, meta)
    tail = torch.tensor([r.tok.encode(suffix, add_special_tokens=False)], device=r.device,
                        dtype=enc["input_ids"].dtype)
    ids = torch.cat([enc["input_ids"], tail], dim=1)
    extra = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
    torch.cuda.synchronize()
    t1 = time.time()
    torch.cuda.reset_peak_memory_stats()
    out = r.model(input_ids=ids, logits_to_keep=1, **extra)
    torch.cuda.synchronize()
    t2 = time.time()
    lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1).cpu().numpy()
    logp, mass = readout(lp, letter_ids)
    return {"logp": logp, "mass": mass, "prompt_len": int(ids.shape[1]),
            "n_visual_tokens": int((enc["input_ids"] == r.model.config.video_token_id).sum()),
            "t_encode": t1 - t0, "t_forward": t2 - t1,
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--frames", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if cfg.get("hf_home"):
        os.environ.setdefault("HF_HOME", cfg["hf_home"])

    items = [it for it in read_jsonl(os.path.join(cfg["out_dir"], "items.jsonl"))
             if it["split"] == cfg["pilot"] and it.get("video_path")]
    done = {(r["id"], r["nframes"]) for r in read_jsonl(a.out) if "error" not in r}
    todo = [it for it in items if any((it["id"], nf) not in done for nf in a.frames)][: a.limit or None]
    if not todo:
        return print("nothing to do")

    from egee.runner import Runner
    r = Runner(cfg["model"], cfg["dtype"], cfg["attn_implementation"], quant=cfg.get("quantization"))
    suffix, max_pixels = cfg["probe"]["suffix"], cfg["video"]["max_pixels"]
    warmed = False
    for i, it in enumerate(todo):
        t0 = time.time()
        decoded, fps, th, tw = decode_all(it["video_path"], max_pixels)
        t_dec = time.time() - t0
        msg = []
        for nf in a.frames:
            if (it["id"], nf) in done:
                continue
            frames, meta = pick(decoded, fps, th, tw, nf, it.get("start"), it.get("end"))
            if not warmed:  # one untimed pass so CUDA start-up is not counted in the first timing
                first_look(r, it, suffix, frames, meta)
                warmed = True
            try:
                rec = first_look(r, it, suffix, frames, meta)
                top = max(rec["logp"], key=rec["logp"].get)
                msg.append(f"{nf}f:{top}{'+' if top == it['answer'] else '-'} vis={rec['n_visual_tokens']} "
                           f"fwd={rec['t_forward']:.2f}s mem={rec['peak_mem_gb']:.1f}G")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rec = {"error": "oom"}
                msg.append(f"{nf}f:OOM")
            rec.update(id=it["id"], benchmark=it["benchmark"], answer=it["answer"], nframes=nf,
                       t_decode_video=t_dec, model=cfg["model"])
            append_jsonl(a.out, rec)
        del decoded
        print(f"[{i + 1}/{len(todo)}] {it['id']} decode={t_dec:.1f}s " + " | ".join(msg), flush=True)


if __name__ == "__main__":
    main()
