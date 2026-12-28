"""Next-token selection from a logits vector of shape (vocab_size,)."""

import numpy as np

from python.ops import softmax


def sample_greedy(logits):
    """Pick the single most likely token."""
    return int(np.argmax(logits))


def sample_token(logits, temperature=1.0, top_k=None, top_p=None, rng=None):
    """Sample one token id.

    temperature: <1 sharper, >1 flatter; 0 means greedy.
    top_k:       keep only the k most likely tokens.
    top_p:       keep the smallest set of tokens whose total probability >= top_p.
    """
    if temperature is None or temperature <= 0:
        return sample_greedy(logits)

    rng = rng if rng is not None else np.random.default_rng()
    logits = np.asarray(logits, dtype=np.float64) / temperature

    if top_k is not None and 0 < top_k < logits.shape[-1]:
        # value of the k-th largest logit; everything below it is dropped
        kth = np.partition(logits, -top_k)[-top_k]
        logits = np.where(logits < kth, -np.inf, logits)

    probs = softmax(logits)

    if top_p is not None and 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        cumulative = np.cumsum(probs[order])
        # keep tokens up to and including the one that crosses top_p
        cutoff = int(np.searchsorted(cumulative, top_p)) + 1
        keep = order[:cutoff]
        filtered = np.zeros_like(probs)
        filtered[keep] = probs[keep]
        probs = filtered / filtered.sum()

    return int(rng.choice(probs.shape[-1], p=probs))
