"""Teammate check (2026-12-15): answer readouts early in the stored reasoning, at 8/16/32/64 tokens.

The teammate repo (V-Map, Video-R1-7B) stops at the first of 0/8/16/32/64/128/256/512 reasoning tokens
where the option-normalized top-two margin is >= .75, and finds that a fixed 32-token readout (Fixed32)
does as well. Our stored probes have 0 and 128/256/512 but not 8/16/32/64. This script does no new
generation: it feeds the stored reasoning tokens back in and reads the answer at those cuts, with the
same suffix as our probes, with the video and (cheaply) without it. 0 and 128 are read again to check the
replay against the stored probes. It also records whether the unrestricted next-token argmax is one of the
option letters, which is V-Map's validity rule. Resumable per id.

  python scripts/run_early_readouts.py --config configs/test_8b.json --out ../runs/early/test_8b.jsonl
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from egee.io import append_jsonl, load_config, read_jsonl  # noqa: E402
from egee.probe import letter_token_ids, readout  # noqa: E402
from egee.prompts import option_letters  # noqa: E402
from egee.video import sample_frames  # noqa: E402

V_CUTS = (0, 8, 16, 32, 64, 128)
NOV_CUTS = (0, 8, 16, 32, 64)


@torch.no_grad()
def readouts(r, item, cot_ids, positions, suffix, frames=None, meta=None, with_video=True):
    """As Runner.probe_along (one prefill, then crop the cache back to each cut), plus the argmax check."""
    from transformers import DynamicCache

    letter_ids = letter_token_ids(r.tok, option_letters(item))
    option_ids = {i for ids in letter_ids.values() for i in ids}
    enc = r.encode(r.prompt_text(item, with_video), frames if with_video else None, meta)
    prompt_ids = enc["input_ids"]
    P = prompt_ids.shape[1]
    suffix_ids = torch.tensor([r.tok.encode(suffix, add_special_tokens=False)], device=r.device)
    cot = torch.tensor([list(cot_ids[: max(positions)])], device=r.device, dtype=prompt_ids.dtype)
    cache = DynamicCache()
    extra = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
    r._forward(torch.cat([prompt_ids, cot], dim=1), cache, 0, **extra)
    res = {}
    for pos in sorted(set(positions), reverse=True):
        cache.crop(P + pos)
        out = r._forward(suffix_ids, cache, P + pos)
        lp_t = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        am = int(lp_t.argmax())
        logp, mass = readout(lp_t.cpu().numpy(), letter_ids)
        res[str(pos)] = {"logp": logp, "mass": mass, "valid": am in option_ids, "argmax": r.tok.decode([am])}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--decode-workers", type=int, default=2)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if cfg.get("hf_home"):
        os.environ.setdefault("HF_HOME", cfg["hf_home"])

    items = [it for it in read_jsonl(os.path.join(cfg["out_dir"], "items.jsonl"))
             if it["split"] == cfg["pilot"] and it.get("video_path")]
    trajs = {t["id"]: t for t in read_jsonl(os.path.join(cfg["out_dir"], "trajectories.jsonl"))}
    done = {r["id"] for r in read_jsonl(a.out) if "error" not in r}
    todo = [it for it in items if it["id"] in trajs and it["id"] not in done][: a.limit or None]
    if not todo:
        return print("nothing to do")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    from egee.runner import Runner
    r = Runner(cfg["model"], cfg["dtype"], cfg["attn_implementation"], quant=cfg.get("quantization"))
    suffix, v = cfg["probe"]["suffix"], cfg["video"]

    def decode(it):
        t0 = time.time()
        frames, meta = sample_frames(it["video_path"], v["nframes"], v["max_pixels"], it.get("start"), it.get("end"))
        return frames, meta, time.time() - t0

    pool = ThreadPoolExecutor(max_workers=a.decode_workers)
    ahead = 3
    futs = {k: pool.submit(decode, todo[k]) for k in range(min(ahead, len(todo)))}
    for i, it in enumerate(todo):
        if i + ahead < len(todo):
            futs[i + ahead] = pool.submit(decode, todo[i + ahead])
        tr = trajs[it["id"]]
        cot, n = tr["cot_token_ids"], tr["n_cot_tokens"]
        rec = {"id": it["id"], "benchmark": it["benchmark"], "answer": it["answer"], "n_cot": n,
               "model": cfg["model"]}
        try:
            frames, meta, t_dec = futs.pop(i).result()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            rec["V"] = readouts(r, it, cot, [p for p in V_CUTS if p == 0 or p < n], suffix, frames, meta, True)
            torch.cuda.synchronize()
            t1 = time.time()
            rec["noV"] = readouts(r, it, cot, [p for p in NOV_CUTS if p == 0 or p < n], suffix, with_video=False)
            torch.cuda.synchronize()
            rec.update(t_decode=t_dec, t_V=t1 - t0, t_noV=time.time() - t1,
                       peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
            msg = " ".join(f"{p}:{max(x['logp'], key=x['logp'].get)}{'' if x['valid'] else '!'}"
                           for p, x in sorted(rec["V"].items(), key=lambda kv: int(kv[0])))
            print(f"[{i + 1}/{len(todo)}] {it['id']} n={n} gold={it['answer']} {msg} "
                  f"dec={t_dec:.1f}s V={rec['t_V']:.2f}s noV={rec['t_noV']:.2f}s mem={rec['peak_mem_gb']:.1f}G",
                  flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rec["error"] = "oom"
            print(f"[{i + 1}/{len(todo)}] {it['id']} OOM", flush=True)
        except Exception as e:  # keep going; the record says what failed
            rec["error"] = f"{type(e).__name__}: {e}"
            print(f"[{i + 1}/{len(todo)}] {it['id']} ERROR {rec['error']}", flush=True)
        append_jsonl(a.out, rec)
    pool.shutdown()


if __name__ == "__main__":
    main()
