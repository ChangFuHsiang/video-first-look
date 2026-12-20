"""Readout of the option-letter distribution from next-token log-probs (design doc §4.2, §9.3).

Pure numpy so it can be tested without a model.
"""
import math

import numpy as np


def letter_token_ids(tokenizer, letters):
    """For each letter collect the single-token ids of 'A' and ' A' (both variants are summed)."""
    out = {}
    for L in letters:
        ids = set()
        for s in (L, " " + L):
            enc = tokenizer.encode(s, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        if not ids:
            raise ValueError(f"letter {L!r} has no single-token encoding")
        out[L] = sorted(ids)
    return out


def logsumexp(xs):
    m = max(xs)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(x - m) for x in xs))


def readout(logprobs, letter_ids):
    """logprobs: 1-D array of next-token log-softmax over the vocabulary.

    Returns (normalized log-probs per letter, letter_mass before normalization)."""
    lp = {L: logsumexp([float(logprobs[i]) for i in ids]) for L, ids in letter_ids.items()}
    z = logsumexp(list(lp.values()))
    mass = math.exp(z) if z > -math.inf else 0.0
    return {L: v - z for L, v in lp.items()}, mass


def log_softmax(logits):
    x = np.asarray(logits, dtype=np.float64)
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))


def to_probs(logp):
    return {L: math.exp(v) for L, v in logp.items()}
