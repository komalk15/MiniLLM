"""Pure-NumPy GPT-2 (124M) forward pass with KV cache. No PyTorch / transformers."""

from pathlib import Path

import numpy as np

from python.config import GPT2Config
from python.ops import causal_mask, gelu_new, layer_norm, linear, softmax
from python.weights import load_weights


class KVCache:
    """Keys and values of every token processed so far, for every layer.

    Preallocated to the full context so each step only writes one slice
    (no array copying):  k, v: (n_layer, n_head, n_positions, head_dim).
    Only the first `length` positions are valid.
    """

    def __init__(self, cfg):
        shape = (cfg.n_layer, cfg.n_head, cfg.n_positions, cfg.head_dim)
        self.k = np.zeros(shape, dtype=np.float32)
        self.v = np.zeros(shape, dtype=np.float32)
        self.length = 0  # number of cached tokens


def multi_head_attention(x, layer_idx, weights, cfg, cache=None):
    """Causal multi-head self-attention.  x: (T, n_embd) -> (T, n_embd).

    Without a cache, the T tokens attend to each other.
    With a cache, they are new tokens: their k, v are appended to the cache
    and they attend to all S = past + T tokens.
    """
    T, n_embd = x.shape
    p = f"h.{layer_idx}.attn"

    # Conv1D weights are (in, out): plain x @ W + b.  (T, 3*n_embd)
    qkv = linear(x, weights[f"{p}.c_attn.weight"], weights[f"{p}.c_attn.bias"])
    
    q, k, v = np.split(qkv, 3, axis=-1)  # each (T, n_embd)

    # (T, n_embd) -> (T, n_head, head_dim) -> (n_head, T, head_dim)
    def heads(t):
        return t.reshape(T, cfg.n_head, cfg.head_dim).transpose(1, 0, 2)

    q, k, v = heads(q), heads(k), heads(v)

    if cache is not None:
        past = cache.length
        S = past + T
        cache.k[layer_idx, :, past:S] = k  # store the new tokens' keys/values
        cache.v[layer_idx, :, past:S] = v
        k = cache.k[layer_idx, :, :S]  # (n_head, S, head_dim): old + new
        v = cache.v[layer_idx, :, :S]
    S = k.shape[1]

    scale = np.float32(1.0 / np.sqrt(cfg.head_dim))
    scores = (q @ k.transpose(0, 2, 1)) * scale  # (n_head, T, S)
    scores = scores + causal_mask(T, S)  # mask BEFORE softmax
    attn = softmax(scores, axis=-1)

    out = attn @ v  # (n_head, T, head_dim)
    out = out.transpose(1, 0, 2).reshape(T, n_embd)  # merge heads

    return linear(out, weights[f"{p}.c_proj.weight"], weights[f"{p}.c_proj.bias"])


def mlp(x, layer_idx, weights):
    """Feed-forward: c_fc (768->3072) -> gelu_new -> c_proj (3072->768)."""
    p = f"h.{layer_idx}.mlp"
    h = linear(x, weights[f"{p}.c_fc.weight"], weights[f"{p}.c_fc.bias"])
    h = gelu_new(h)
    return linear(h, weights[f"{p}.c_proj.weight"], weights[f"{p}.c_proj.bias"])


def transformer_block(x, layer_idx, weights, cfg, cache=None):
    """Pre-LN block: x + attn(ln_1(x)), then x + mlp(ln_2(x))."""
    p = f"h.{layer_idx}"
    eps = cfg.layer_norm_epsilon

    h = layer_norm(x, weights[f"{p}.ln_1.weight"], weights[f"{p}.ln_1.bias"], eps)
    x = x + multi_head_attention(h, layer_idx, weights, cfg, cache)

    h = layer_norm(x, weights[f"{p}.ln_2.weight"], weights[f"{p}.ln_2.bias"], eps)
    x = x + mlp(h, layer_idx, weights)
    return x


class GPT2:
    """GPT-2 124M inference model in pure NumPy."""

    def __init__(self, config, weights):
        self.cfg = config
        self.weights = weights

    @classmethod
    def from_dir(cls, model_dir):
        model_dir = Path(model_dir)
        config = GPT2Config.from_json(model_dir / "config.json")
        weights = load_weights(model_dir / "model.safetensors")
        return cls(config, weights)

    def new_cache(self):
        return KVCache(self.cfg)

    def forward(self, token_ids, cache=None):
        """Forward pass. Returns float32 logits of shape (T, vocab_size).

        cache=None : process token_ids as the whole sequence (no caching).
        cache given: token_ids are the NEXT tokens after the cache's contents.
                     Prefill = pass the whole prompt; decode = pass 1 token.
        """
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim == 2 and ids.shape[0] == 1:
            ids = ids[0]
        if ids.ndim != 1:
            raise ValueError(f"Expected 1D token_ids or shape (1, T), got {ids.shape}")

        T = ids.shape[0]
        past = cache.length if cache is not None else 0
        if T == 0 or past + T > self.cfg.n_positions:
            raise ValueError(
                f"{past} cached + {T} new tokens out of range [1, {self.cfg.n_positions}]"
            )

        w = self.weights
        # Real positions continue after the cached tokens (NOT from 0).
        positions = np.arange(past, past + T)
        x = w["wte.weight"][ids] + w["wpe.weight"][positions]  # (T, n_embd)

        for i in range(self.cfg.n_layer):
            x = transformer_block(x, i, w, self.cfg, cache)

        if cache is not None:
            cache.length += T  # every layer has now stored these T tokens

        x = layer_norm(x, w["ln_f.weight"], w["ln_f.bias"], self.cfg.layer_norm_epsilon)

        # Tied LM head: wte is (vocab, n_embd), so transpose.
        return x @ w["wte.weight"].T
