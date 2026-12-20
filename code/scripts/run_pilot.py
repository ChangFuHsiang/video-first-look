"""Pilot pipeline (design doc §8, §10). Every stage is resumable: it skips items already written.

  python scripts/run_pilot.py --config configs/pilot.json --stage <stage> [--limit N]

stages (in order):
  download   annotations + only the videos the sampled items need (MMVU files, MVBench zips) -> data_dir
  prep       S0 items.jsonl (stratified dev/test split), resolves MVBench video paths
  inspect    load the thinking model, print template / </think> / visual-token facts for one item
  generate   S1 trajectories.jsonl (thinking model, sampling)
  probe      S2+S3 probes.jsonl (V along the trace, noV along the trace, prior, blank0)
  check      V4/V5 on 5 items: cached vs uncached probe, determinism
  instruct   B2 / Anchor readouts with the instruct model -> instruct.jsonl
  analyze    S4-S6 on the pilot items -> report.md, sweep.jsonl, pareto.png
"""
import argparse
import json
import os
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from egee import data as D  # noqa: E402
from egee.io import append_jsonl, done_ids, load_config, read_jsonl, write_jsonl  # noqa: E402


def paths(cfg):
    o = cfg["out_dir"]
    return {k: os.path.join(o, f"{k}.jsonl") for k in ("items", "trajectories", "probes", "instruct", "check")}


def pilot_items(cfg, items):
    return [it for it in items if it["split"] == cfg["pilot"] and it.get("video_path")]


# ---------------- download / prep ----------------
def stage_download(cfg, args):
    from huggingface_hub import hf_hub_download

    dd = cfg["data_dir"]
    mmvu_ann = hf_hub_download(D.MMVU_REPO, "validation.json", repo_type="dataset", local_dir=f"{dd}/mmvu")
    for task in D.MVBENCH_TASKS:
        hf_hub_download(D.MVBENCH_REPO, f"json/{task}.json", repo_type="dataset", local_dir=f"{dd}/mvbench")
    b = cfg["benchmarks"]
    items = D.build_mmvu(mmvu_ann, f"{dd}/mmvu", b["mmvu"]["n_total"], b["mmvu"]["n_dev"], cfg["seed"])
    items += D.build_mvbench(f"{dd}/mvbench/json", f"{dd}/mvbench/video",
                             b["mvbench"]["n_total"], b["mvbench"]["n_dev"], cfg["seed"])
    need = [it for it in items if it["split"] == cfg["pilot"]] if args.pilot_only else items
    for it in need:
        if it["benchmark"] == "mmvu" and not os.path.exists(it["video_path"]):
            hf_hub_download(D.MMVU_REPO, it["video_rel"], repo_type="dataset", local_dir=f"{dd}/mmvu")
    zips = sorted({it["video_zip"] for it in need if it["benchmark"] == "mvbench"})
    for z in zips:
        target = f"{dd}/mvbench/video/{z}"
        if os.path.isdir(target) and os.listdir(target):
            continue
        zp = hf_hub_download(D.MVBENCH_REPO, f"video/{z}.zip", repo_type="dataset", local_dir=f"{dd}/mvbench")
        os.makedirs(target, exist_ok=True)
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(target)
        os.remove(zp)  # keep only the extracted videos
    print("downloaded; mvbench zips:", zips)


def stage_prep(cfg, args):
    dd, b = cfg["data_dir"], cfg["benchmarks"]
    items = D.build_mmvu(f"{dd}/mmvu/validation.json", f"{dd}/mmvu", b["mmvu"]["n_total"], b["mmvu"]["n_dev"],
                         cfg["seed"])
    items += D.build_mvbench(f"{dd}/mvbench/json", f"{dd}/mvbench/video",
                             b["mvbench"]["n_total"], b["mvbench"]["n_dev"], cfg["seed"])
    missing = D.resolve_mvbench_paths(items, f"{dd}/mvbench/video")
    for it in items:
        if it["benchmark"] == "mmvu" and not os.path.exists(it["video_path"]):
            it["video_path"] = None
        it["in_pilot"] = it["split"] == cfg["pilot"]
    write_jsonl(paths(cfg)["items"], items)
    pil = [it for it in items if it["in_pilot"]]
    print(f"items={len(items)} pilot={len(pil)} pilot_with_video={sum(bool(it['video_path']) for it in pil)} "
          f"mvbench_unresolved={missing}")


# ---------------- model stages ----------------
def _frames(cfg, it):
    from egee.video import sample_frames
    v = cfg["video"]
    return sample_frames(it["video_path"], v["nframes"], v["max_pixels"], it.get("start"), it.get("end"))


def stage_inspect(cfg, args):
    from egee.runner import Runner
    it = pilot_items(cfg, read_jsonl(paths(cfg)["items"]))[0]
    r = Runner(cfg["model"], cfg["dtype"], cfg["attn_implementation"], quant=cfg.get("quantization"))
    frames, meta = _frames(cfg, it)
    print("frames", frames.shape, meta)
    r.inspect(it, frames, meta)


def stage_generate(cfg, args):
    from egee.runner import Runner
    p = paths(cfg)
    items = pilot_items(cfg, read_jsonl(p["items"]))
    done = done_ids(p["trajectories"])
    todo = [it for it in items if it["id"] not in done][: args.limit or None]
    if not todo:
        return print("nothing to generate")
    r = Runner(cfg["model"], cfg["dtype"], cfg["attn_implementation"], quant=cfg.get("quantization"))
    for i, it in enumerate(todo):
        frames, meta = _frames(cfg, it)
        rec = r.generate(it, frames, meta, cfg["generation"], cfg["seed"])
        rec.update(id=it["id"], model=cfg["model"], seed=cfg["seed"], gen_params=cfg["generation"])
        append_jsonl(p["trajectories"], rec)
        print(f"[{i + 1}/{len(todo)}] {it['id']} cot={rec['n_cot_tokens']} trunc={rec['truncated']} "
              f"t={rec['t_generate']:.0f}s", flush=True)


def stage_probe(cfg, args):
    from egee.checkpoints import find_checkpoints
    from egee.runner import Runner
    from egee.video import blank_like
    p, pc = paths(cfg), cfg["probe"]
    items = {it["id"]: it for it in read_jsonl(p["items"])}
    done = done_ids(p["probes"])
    trajs = [t for t in read_jsonl(p["trajectories"]) if t["id"] not in done][: args.limit or None]
    if not trajs:
        return print("nothing to probe")
    r = Runner(cfg["model"], cfg["dtype"], cfg["attn_implementation"], quant=cfg.get("quantization"))
    for i, tr in enumerate(trajs):
        it = items[tr["id"]]
        frames, meta = _frames(cfg, it)
        cot = tr["cot_token_ids"]
        ckpts, sub = find_checkpoints(r.pieces(cot), pc["fixed_interval"], pc["budgets"], pc["max_ckpts"])
        pos = [c["pos"] for c in ckpts]
        V = r.probe_along(it, cot, pos, pc["suffix"], frames, meta, with_video=True)
        noV = r.probe_along(it, cot, pos, pc["suffix"], with_video=False) if "noV_cot" in pc["branches"] else {}
        prior = r.probe_along(it, [], [0], pc["suffix"], with_video=False)[0]
        blank = r.probe_along(it, [], [0], pc["suffix"], blank_like(frames), meta)[0] \
            if "blank0" in pc["branches"] else None
        rec = {"id": it["id"], "subsampled": sub, "ckpts": [], "prior": {"logp": prior[0], "mass": prior[1]},
               "blank0": {"logp": blank[0], "mass": blank[1]} if blank else None}
        for c in ckpts:
            q = c["pos"]
            c = dict(c, V={"logp": V[q][0], "mass": V[q][1]},
                     noV={"logp": noV[q][0], "mass": noV[q][1]} if q in noV else None)
            rec["ckpts"].append(c)
        append_jsonl(p["probes"], rec)
        print(f"[{i + 1}/{len(trajs)}] {it['id']} ckpts={len(ckpts)}", flush=True)


def stage_check(cfg, args):
    """V4 (cached vs uncached) and V5 (determinism) on 5 items."""
    import math
    from egee.runner import Runner
    p, pc = paths(cfg), cfg["probe"]
    items = {it["id"]: it for it in read_jsonl(p["items"])}
    r = Runner(cfg["model"], cfg["dtype"], cfg["attn_implementation"], quant=cfg.get("quantization"))
    worst = 0.0
    for tr in read_jsonl(p["trajectories"])[:5]:
        it = items[tr["id"]]
        frames, meta = _frames(cfg, it)
        cot = tr["cot_token_ids"]
        cut = [0, len(cot) // 2, len(cot)]
        cached = r.probe_along(it, cot, cut, pc["suffix"], frames, meta)
        again = r.probe_along(it, cot, cut, pc["suffix"], frames, meta)
        for q in cut:
            un = r.probe_once(it, pc["suffix"], frames, meta, cot_ids=cot[:q])
            d = max(abs(math.exp(cached[q][0][L]) - math.exp(un[0][L])) for L in un[0])
            worst = max(worst, d)
            det = all(abs(cached[q][0][L] - again[q][0][L]) < 1e-6 for L in un[0])
            append_jsonl(p["check"], {"id": it["id"], "pos": q, "max_prob_diff_cached_vs_uncached": d,
                                      "deterministic": det})
    print("V4 worst prob diff:", worst, "(threshold 0.05)")


def stage_instruct(cfg, args):
    from egee.runner import Runner
    p = paths(cfg)
    items = pilot_items(cfg, read_jsonl(p["items"]))
    done = done_ids(p["instruct"])
    todo = [it for it in items if it["id"] not in done][: args.limit or None]
    if not todo:
        return print("nothing to do")
    r = Runner(cfg["instruct_model"], cfg["dtype"], cfg["attn_implementation"], quant=cfg.get("quantization"))
    for it in todo:
        frames, meta = _frames(cfg, it)
        V = r.direct_answer(it, frames, meta)
        prior = r.direct_answer(it, with_video=False)
        append_jsonl(p["instruct"], {"id": it["id"], "V": {"logp": V[0], "mass": V[1]},
                                     "prior": {"logp": prior[0], "mass": prior[1]}})


# ---------------- analysis ----------------
def stage_analyze(cfg, args):
    from egee.report import write_report
    p = paths(cfg)
    write_report(cfg, read_jsonl(p["items"]), read_jsonl(p["trajectories"]), read_jsonl(p["probes"]),
                 read_jsonl(p["instruct"]), cfg["out_dir"])


STAGES = {"download": stage_download, "prep": stage_prep, "inspect": stage_inspect, "generate": stage_generate,
          "probe": stage_probe, "check": stage_check, "instruct": stage_instruct, "analyze": stage_analyze}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", required=True, choices=list(STAGES))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pilot-only", action="store_true", help="download: only videos of pilot items")
    a = ap.parse_args()
    c = load_config(a.config)
    os.makedirs(c["out_dir"], exist_ok=True)
    if c.get("hf_home"):
        os.environ.setdefault("HF_HOME", c["hf_home"])
    STAGES[a.stage](c, a)
