import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from python.ops import (
    linear,
    layer_norm,
    gelu_new,
    softmax,
    causal_mask,
)

# 1. linear
x = np.array([[1.0, 2.0]], dtype=np.float32)
w = np.array([[3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
b = np.array([1.0, -1.0], dtype=np.float32)
assert np.allclose(linear(x, w, b), np.array([[14.0, 15.0]], dtype=np.float32))
print("Linear passed!")

# 2. layer_norm
x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
ln_w = np.ones(4, dtype=np.float32)
ln_b = np.zeros(4, dtype=np.float32)
out = layer_norm(x, ln_w, ln_b)
assert np.allclose(np.mean(out, axis=-1), 0.0, atol=1e-6)
assert np.allclose(np.var(out, axis=-1), 1.0, atol=1e-4)
print("LayerNorm passed!")

# 3. gelu_new (compare against GPT-2 reference values)
x = np.array([-2.0, 0.0, 2.0], dtype=np.float32)
expected = np.array([-0.0454023, 0.0, 1.9545977], dtype=np.float32)
assert np.allclose(gelu_new(x), expected, atol=1e-5)
assert gelu_new(x).dtype == np.float32
print("GELU passed!")

# 4. softmax (including large values for numerical stability)
x = np.array([2.0, 1.0, 0.5], dtype=np.float32)
probs = softmax(x)
assert np.allclose(np.sum(probs), 1.0)

large = np.array([1000.0, 1001.0, 1002.0], dtype=np.float32)
large_probs = softmax(large)
assert np.isfinite(large_probs).all()
assert np.allclose(np.sum(large_probs), 1.0)
print("Softmax passed!")

# 5. causal_mask (prefill q_len == k_len and KV-cache decode q_len < k_len)
m_prefill = causal_mask(3, 3)
assert m_prefill.shape == (3, 3)
assert m_prefill.dtype == np.float32
assert np.all(m_prefill[np.tril_indices(3)] == 0.0)
assert np.all(np.isneginf(m_prefill[np.triu_indices(3, k=1)]))

m_decode = causal_mask(1, 5)
assert m_decode.shape == (1, 5)
assert np.all(m_decode == 0.0)

# chunked prefill: 2 new tokens after 3 cached -> new token 0 must not see new token 1
m_chunk = causal_mask(2, 5)
assert np.all(m_chunk[0, :4] == 0.0) and np.isneginf(m_chunk[0, 4])
assert np.all(m_chunk[1] == 0.0)
print("Causal mask passed!")


