"""Uniform frame sampling with PyAV (design doc §5.5). Same frames feed every branch of an item."""
import math

import numpy as np


def _target_size(h, w, max_pixels, factor=32):
    scale = min(1.0, math.sqrt(max_pixels / float(h * w)))
    nh = max(factor, int(round(h * scale / factor)) * factor)
    nw = max(factor, int(round(w * scale / factor)) * factor)
    while nh * nw > max_pixels and (nh > factor or nw > factor):
        if nh >= nw:
            nh -= factor
        else:
            nw -= factor
    return nh, nw


def uniform_indices(total, nframes, lo=0, hi=None):
    hi = total - 1 if hi is None else min(hi, total - 1)
    lo = max(0, min(lo, hi))
    if hi <= lo:
        return [lo] * nframes
    return [int(round(lo + (hi - lo) * (i + 0.5) / nframes - 0.5)) for i in range(nframes)]


def sample_frames(path, nframes=32, max_pixels=200704, start=None, end=None):
    """Returns (frames uint8 [T,H,W,3], meta dict with fps / total_num_frames / frames_indices)."""
    import av  # imported lazily so the rest of the package works without PyAV

    with av.open(path) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 25.0)
        decoded = []
        th = tw = None
        for frame in container.decode(stream):
            if th is None:
                th, tw = _target_size(frame.height, frame.width, max_pixels)
            decoded.append(frame.to_image().resize((tw, th)))
    total = len(decoded)
    if total == 0:
        raise RuntimeError(f"no frames decoded from {path}")
    lo = int(start * fps) if start is not None else 0
    hi = int(end * fps) if end is not None else total - 1
    idx = uniform_indices(total, nframes, lo, hi)
    frames = np.stack([np.asarray(decoded[i]) for i in idx]).astype(np.uint8)
    meta = {"fps": fps, "total_num_frames": total, "frames_indices": idx,
            "duration": total / fps, "height": int(th), "width": int(tw)}
    return frames, meta


def blank_like(frames):
    return np.zeros_like(frames)


def shuffled_like(frames, seed=0):
    rng = np.random.default_rng(seed)
    return frames[rng.permutation(len(frames))]
