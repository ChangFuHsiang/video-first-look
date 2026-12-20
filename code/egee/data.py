"""S0: build items.jsonl (design doc §5.2, §5.3, §9.1).

Pilot scope (workstation, 12 GB GPU):
  * MMVU      : multiple-choice items of yale-nlp/MMVU validation.json (5 options each), stratified by subject.
  * MVBench   : the 14 tasks whose videos come from the small zips. Excluded for the pilot:
                perception.zip tasks (11 GB: object_shuffle, action_count, state_change, character_order),
                fine_grained_pose (NTU RGB+D, manual license), episodic_reasoning (TVQA frame folders).
Video-MME and VideoMMMU are left for the full run.
"""
import json
import os
import random
from collections import defaultdict

# task -> (zip stem holding its videos, uses start/end bound, coarse type)
# zip stems and bound flags follow MVBench's evaluation notebook (Ask-Anything/video_chat2/mvbench.ipynb).
MVBENCH_TASKS = {
    "action_sequence": ("star", True, "perception"),
    "action_prediction": ("star", True, "perception"),
    "object_interaction": ("star", True, "perception"),
    "action_antonym": ("ssv2_video", False, "perception"),
    "fine_grained_action": ("Moments_in_Time_Raw", False, "perception"),
    "unexpected_action": ("FunQA_test", False, "perception"),
    "object_existence": ("clevrer", False, "perception"),
    "moving_direction": ("clevrer", False, "perception"),
    "moving_count": ("clevrer", False, "perception"),
    "moving_attribute": ("clevrer", False, "perception"),
    "counterfactual_inference": ("clevrer", False, "reasoning"),
    "action_localization": ("sta", True, "perception"),
    "scene_transition": ("scene_qa", False, "perception"),
    "egocentric_navigation": ("vlnqa", False, "perception"),
}
MVBENCH_REPO = "OpenGVLab/MVBench"
MMVU_REPO = "yale-nlp/MMVU"


def _stratified_order(groups, rng):
    """Round-robin over shuffled groups, so any prefix is stratified."""
    keys = sorted(groups)
    rng.shuffle(keys)
    pools = {k: list(groups[k]) for k in keys}
    for k in keys:
        rng.shuffle(pools[k])
    order = []
    while any(pools.values()):
        for k in keys:
            if pools[k]:
                order.append(pools[k].pop())
    return order


def _split(order, n_total, n_dev):
    """First n_dev items of the round-robin order are dev (stratified prefix), the rest test."""
    out = []
    for i, it in enumerate(order[:n_total]):
        it = dict(it)
        it["split"] = "dev" if i < n_dev else "test"
        out.append(it)
    return out


def build_mmvu(ann_path, video_root, n_total, n_dev, seed):
    with open(ann_path) as f:
        data = json.load(f)
    groups = defaultdict(list)
    for e in data:
        if e["question_type"] != "multiple-choice":
            continue
        letters = sorted(e["choices"])
        options = [e["choices"][L] for L in letters]
        if any(not o for o in options) or e["answer"] not in letters:
            continue
        rel = e["video"].split("/resolve/main/", 1)[1]  # videos/<Subject>/<n>.mp4
        subj = e["metadata"]["subject"]
        groups[subj].append({
            "id": f"mmvu/{e['id']}",
            "benchmark": "mmvu",
            "video_rel": rel,
            "video_path": os.path.join(video_root, rel),
            "start": None, "end": None,
            "question": e["question"],
            "options": options,
            "answer": e["answer"],
            "task_type": subj,
            "coarse_type": "reasoning",
        })
    rng = random.Random(f"mmvu-{seed}")
    return _split(_stratified_order(groups, rng), n_total, n_dev)


def build_mvbench(json_dir, video_root, n_total, n_dev, seed):
    groups = defaultdict(list)
    for task, (zip_stem, bound, coarse) in MVBENCH_TASKS.items():
        with open(os.path.join(json_dir, f"{task}.json")) as f:
            data = json.load(f)
        for i, e in enumerate(data):
            cands = e["candidates"]
            if len(cands) < 2 or e["answer"] not in cands:
                continue
            groups[task].append({
                "id": f"mvbench/{task}/{i}",
                "benchmark": "mvbench",
                "video_rel": e["video"],
                "video_zip": zip_stem,
                "video_path": None,  # resolved after the zips are extracted (resolve_mvbench_paths)
                "start": e.get("start") if bound else None,
                "end": e.get("end") if bound else None,
                "question": e["question"],
                "options": list(cands),
                "answer": "ABCDEFGH"[cands.index(e["answer"])],
                "task_type": task,
                "coarse_type": coarse,
            })
    rng = random.Random(f"mvbench-{seed}")
    return _split(_stratified_order(groups, rng), n_total, n_dev)


def resolve_mvbench_paths(items, video_root):
    """Map each MVBench item to a file under <video_root>/<zip_stem>/ by basename.

    The folder layout inside each zip is not documented, so we index files by basename per zip.
    Returns the number of items that could not be resolved.
    """
    index = {}
    for zip_stem in {it["video_zip"] for it in items if it["benchmark"] == "mvbench"}:
        d = os.path.join(video_root, zip_stem)
        idx = {}
        for root, _, files in os.walk(d):
            for fn in files:
                idx.setdefault(fn, os.path.join(root, fn))
                stem = os.path.splitext(fn)[0]
                idx.setdefault(stem, os.path.join(root, fn))
        index[zip_stem] = idx
    missing = 0
    for it in items:
        if it["benchmark"] != "mvbench":
            continue
        idx = index.get(it["video_zip"], {})
        rel = it["video_rel"]
        p = idx.get(os.path.basename(rel)) or idx.get(os.path.splitext(os.path.basename(rel))[0])
        it["video_path"] = p
        if p is None:
            missing += 1
    return missing
