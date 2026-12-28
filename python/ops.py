import numpy as np

def linear(x, w, b):
    return x @ w + b

def layer_norm(x, w, b, eps=1e-5):

    mean = np.mean(x, axis=-1, keepdims=True)

    var = np.var(x, axis=-1, keepdims=True)

    normalized = (x - mean) / np.sqrt(var + eps)

    return normalized * w + b

_GELU_C = np.float32(np.sqrt(2.0 / np.pi))  # float32: a NumPy float64 scalar would upcast arrays (NumPy 2)


def gelu_new(x):

    return 0.5 * x * (
        1 + np.tanh(
            _GELU_C *
            (x + 0.044715 * x**3)
        )
    )

def softmax(x, axis=-1):

    shifted = x - np.max(
        x, axis=axis, keepdims=True
    )

    exp_x = np.exp(shifted)

    return exp_x / np.sum(
        exp_x, axis=axis, keepdims=True
    )
def causal_mask(q_len, k_len):
    mask = np.triu(
        np.full((q_len, k_len), -np.inf, dtype=np.float32),
        k=k_len - q_len + 1,
    )

    return mask
