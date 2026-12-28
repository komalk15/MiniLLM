import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from python.model import GPT2


def main():
    model_dir = ROOT_DIR / "weights" / "gpt2"
    ref_dir = ROOT_DIR / "tests" / "reference"

    input_ids = np.load(ref_dir / "input_ids.npy")
    ref_logits = np.load(ref_dir / "logits.npy")

    print("Loading NumPy GPT-2 model...")
    model = GPT2.from_dir(model_dir)

    print(f"Running forward pass on input_ids shape {input_ids.shape}...")
    all_logits = model.forward(input_ids)
    np_logits = all_logits[-1]  # final token logits: (vocab_size,)

    abs_diff = np.abs(np_logits - ref_logits)
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))
    cos_sim = float(
        np.dot(np_logits, ref_logits)
        / (np.linalg.norm(np_logits) * np.linalg.norm(ref_logits))
    )

    np_top1 = int(np.argmax(np_logits))
    ref_top1 = int(np.argmax(ref_logits))

    print(f"\nMax abs diff:      {max_abs_diff:.6e}")
    print(f"Mean abs diff:     {mean_abs_diff:.6e}")
    print(f"Cosine similarity: {cos_sim:.8f}")
    print(f"NumPy top-1 ID:    {np_top1}")
    print(f"PyTorch top-1 ID:  {ref_top1}")

    assert np_logits.dtype == np.float32, f"Expected float32 logits, got {np_logits.dtype}"
    assert np.isfinite(np_logits).all(), "NumPy logits contain NaN or Inf!"
    assert np_top1 == ref_top1, f"Top-1 mismatch: {np_top1} != {ref_top1}"
    assert max_abs_diff < 1e-3, f"Max diff too large: {max_abs_diff}"

    print("\nMatch passed! NumPy GPT-2 forward pass agrees with PyTorch.")

    check_kv_cache(model, input_ids.reshape(-1).tolist())


def check_kv_cache(model, prompt_ids, steps=20):
    """Cached decoding must give the same logits as a full forward pass."""
    print(f"\nChecking KV cache: prefill {len(prompt_ids)} tokens + {steps} decode steps...")

    ids = list(prompt_ids)
    cache = model.new_cache()

    # Prefill: every position's logits must match the uncached pass.
    cached = model.forward(ids, cache)
    full = model.forward(ids)
    worst = float(np.max(np.abs(cached - full)))
    assert cache.length == len(ids)

    for _ in range(steps):
        next_id = int(np.argmax(cached[-1]))
        ids.append(next_id)

        cached = model.forward([next_id], cache)  # 1 token, uses cache
        full = model.forward(ids)                 # whole sequence, no cache

        assert cached.shape == (1, model.cfg.vocab_size)
        diff = float(np.max(np.abs(cached[-1] - full[-1])))
        worst = max(worst, diff)
        assert int(np.argmax(cached[-1])) == int(np.argmax(full[-1])), "cached top-1 differs"

    # Chunked prefill (3 tokens, then the rest) must also match.
    cache2 = model.new_cache()
    model.forward(ids[:3], cache2)
    chunked = model.forward(ids[3:], cache2)
    worst = max(worst, float(np.max(np.abs(chunked - model.forward(ids)[3:]))))

    print(f"Max abs diff cached vs full: {worst:.6e}")
    assert worst < 1e-3, f"KV cache diverges: {worst}"
    print("KV cache passed! Cached decoding matches full forward.")


if __name__ == "__main__":
    main()
