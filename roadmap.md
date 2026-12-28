GPT-2 124M Inference Engine (Python + NumPy) — Blueprint & Roadmap

Goal: Build a complete GPT-2 124M autoregressive inference engine from scratch using only Python + NumPy (plus safetensors for loading weights). PyTorch and transformers are kept only for generating ground-truth reference outputs to verify correctness.

1. End-to-End Architecture Map

Every tensor shape below assumes batch size B = 1 (single prompt), sequence length T (T <= 1024), and weights/gpt2/config.json hyperparameters: vocab_size = 50257, n_ctx = 1024, n_embd = 768, n_layer = 12, n_head = 12, head_dim = 64, layer_norm_epsilon = 1e-5, activation_function = "gelu_new".

2. Target Project Structure
text
MiniLLM/
├── weights/
│   └── gpt2/                        # [KEEP] Already downloaded locally
│       ├── config.json              # Model hyperparameters
│       ├── model.safetensors        # 160 float32 tensors (primary weight source)
│       ├── vocab.json               # BPE vocab (for Phase 6 pure-Python tokenizer)
│       └── merges.txt               # BPE merges (for Phase 6 pure-Python tokenizer)
│
├── tests/
│   └── reference/                   # [KEEP] Golden outputs from PyTorch GPT-2
│       ├── input_ids.npy            # shape (1, 5), int64: [[464, 2003, 286, 9552, 318]]
│       └── logits.npy               # shape (50257,), float32
│
├── python/
│   ├── venv/                        # [KEEP] Primary venv (torch, transformers, numpy, safetensors)
│   │
│   ├── # --- Reference / Dev Tools (uses HF/PyTorch) ---
│   ├── inspect_weights.py           # [DONE] Inspects local weights/gpt2 shapes
│   ├── reference.py                 # [UPDATE] Point to local weights/gpt2
│   ├── tokenizer.py                 # [UPDATE] Point to local weights/gpt2
│   ├── compare.py                   # [BUILD]  Verify NumPy logits vs tests/reference/logits.npy
│   │
│   ├── # --- Pure NumPy Inference Engine (zero PyTorch/HF) ---
│   ├── config.py                    # [BUILD]  GPT2Config dataclass loaded from config.json
│   ├── weights.py                   # [BUILD]  Load model.safetensors -> dict of NumPy arrays
│   ├── ops.py                       # [BUILD]  linear, layer_norm, gelu_new, softmax, causal_mask
│   ├── model.py                     # [BUILD]  attention, mlp, block, GPT2 forward (+ KV cache in Phase 5)
│   ├── sampler.py                   # [BUILD]  greedy, temperature, top-k, top-p sampling
│   ├── generate.py                  # [BUILD]  CLI entrypoint to generate text from a prompt
│   └── bpe_tokenizer.py             # [BUILD - Phase 6] Pure-Python GPT-2 BPE (vocab.json + merges.txt)
│
└── README.md                        # [OPTIONAL] Usage, benchmarks, architecture notes
Legacy C++ / Duplicate Items (safe to remove or leave archived)
cpp/, src/, include/tensor.h — empty leftovers from the C++ plan.
python/export_weights.py — no longer needed because safetensors.numpy.load_file reads model.safetensors directly (saves ~500 MB of duplicate .bin files).
weights/.venv/ — duplicate virtualenv (only has numpy + safetensors); standardize on python/venv.
3. Changes Needed in Your Existing Code
File	Current Status	What to Change
inspect_weights.py	Done	Already loads local weights/gpt2 with local_files_only=True. No changes needed.
reference.py	Works online only	Replace "openai-community/gpt2" with Path(__file__).resolve().parent.parent / "weights" / "gpt2" and local_files_only=True. Also save full-sequence logits if you want to verify every token position, or keep (50257,) last-token logits. Use Path instead of relative "../tests/reference" so it works from any cwd.
tokenizer.py	Works online only	Replace "openai-community/gpt2" with local model_dir and local_files_only=True. Guard the test print block with if __name__ == "__main__": so importing encode/decode from generate.py doesn't run the test print.
compare.py	Empty	Implement comparison between your NumPy engine logits and logits.npy.
export_weights.py	Unused	Archive or delete (no .bin export needed for Python).
tensor.h, cpp/, src/	Empty	Remove if committing purely to Python.
4. Verified model.safetensors Format

These exact facts were checked against your local model.safetensors:

Total entries: 160 tensors, all float32 (F32).
No transformer. prefix! Keys are bare names:
Embeddings: wte.weight (50257, 768), wpe.weight (1024, 768)
Per layer i = 0..11:
h.{i}.ln_1.weight, h.{i}.ln_1.bias — (768,)
h.{i}.attn.c_attn.weight (768, 2304), h.{i}.attn.c_attn.bias (2304,)
h.{i}.attn.c_proj.weight (768, 768), h.{i}.attn.c_proj.bias (768,)
h.{i}.attn.bias (1, 1, 1024, 1024) — non-learnable causal mask buffer (12 of them; you can ignore them and generate the mask dynamically with np.triu)
h.{i}.ln_2.weight, h.{i}.ln_2.bias — (768,)
h.{i}.mlp.c_fc.weight (768, 3072), h.{i}.mlp.c_fc.bias (3072,)
h.{i}.mlp.c_proj.weight (3072, 768), h.{i}.mlp.c_proj.bias (768,)
Final norm: ln_f.weight, ln_f.bias — (768,)
No lm_head.weight key! It is weight-tied to wte.weight. Compute output logits as x @ wte.T (not x @ wte).
5. Step-by-Step Build Roadmap
Phase 0 — Clean up existing scripts
Fix local paths in reference.py and tokenizer.py (add if __name__ == "__main__": in tokenizer.py).
Optionally remove empty C++ folders and duplicate weights/.venv.
Done when: python reference.py and python tokenizer.py run offline with no errors.
Phase 1 — Config, Weight Loader & Math Ops
python/config.py: GPT2Config.from_json(path) reading weights/gpt2/config.json.
python/weights.py: Load weights/gpt2/model.safetensors via safetensors.safe_open(..., framework="numpy") (or safetensors.numpy.load_file), skipping *.attn.bias mask buffers and verifying expected keys/shapes.
python/ops.py: Pure NumPy building blocks:
linear(x, w, b) → x @ w + b
layer_norm(x, w, b, eps=1e-5) → (x - mean) / sqrt(var + eps) * w + b
gelu_new(x) → 
0.5
𝑥
(
1
+
tanh
⁡
(
2
/
𝜋
(
𝑥
+
0.044715
𝑥
3
)
)
)
0.5x(1+tanh(
2/π
	​

(x+0.044715x
3
)))
softmax(x, axis=-1) → shift by np.max(x, axis=axis, keepdims=True) before np.exp
causal_mask(q_len, k_len) → upper-triangular -inf (or -1e9) mask
Done when: Quick unit checks confirm softmax sums to 1, layer_norm has mean ≈ 0 / var ≈ 1, and weights.py loads all 148 learnable tensors in < 0.5s.
Phase 2 — Full GPT-2 Forward Pass (python/model.py)
Implement clean, readable functions/methods:
multi_head_attention(x, layer_idx, weights, cfg)
mlp(x, layer_idx, weights, cfg)
transformer_block(x, layer_idx, weights, cfg)
GPT2.forward(token_ids) → returns logits (T, 50257) (or (50257,) for last token)
Done when: Passing input_ids [[464, 2003, 286, 9552, 318]] returns finite float32 logits of shape (50257,) with no NaN/Inf.
Phase 3 — Numerical Verification (python/compare.py)
Load input_ids.npy and logits.npy.
Run your NumPy GPT2.forward(...) on the same IDs (note: squeeze (1, 5) → (5,)).
Print and assert:
max_abs_diff (target: < 1e-3, typically ~1e-4 to 1e-5 in float32)
mean_abs_diff (target: < 1e-5)
Cosine similarity (> 0.999999)
Exact top-1 predicted token ID match with PyTorch (argmax equal)
Optional: also compare top-5 predicted tokens and probabilities.
Done when: Exact match passes and diffs are within float32 precision.
Phase 4 — Decoding & Text Generation (python/sampler.py, python/generate.py)
sampler.py:
sample_greedy(logits) (argmax)
sample_token(logits, temperature=1.0, top_k=None, top_p=None, rng=None)
generate.py:
CLI flags: --prompt, --max-new-tokens, --temperature, --top-k, --top-p, --seed
Auto-regressive loop stopping on max_new_tokens, eos_token_id (50256), or n_ctx (1024).
Print tokens/sec speed as a baseline before Phase 5.
Done when: You can run python generate.py --prompt "The future of AI is" --max-new-tokens 30 and get coherent GPT-2 text.
Phase 5 — KV Cache (Real Inference-Engine Engineering)
Add KVCache storing (K, V) per layer of shape (n_head, cached_len, head_dim).
Split execution into:
Prefill: process all prompt tokens once, populate cache.
Decode: process only 1 new token per step using pos = past_len, concat new k, v onto cache, attend against full cached K, V.
Verify cached decode logits match non-cached full-forward logits in compare.py!
Measure the speedup (tokens/sec jump on longer generations).
Phase 6 — Pure-Python BPE Tokenizer (python/bpe_tokenizer.py)
Implement GPT-2's byte-level BPE using weights/gpt2/vocab.json, weights/gpt2/merges.txt, and the GPT-2 regex pre-tokenizer (note: regex is already installed in python/venv).
Verify bpe_tokenizer.encode(text) == hf_tokenizer.encode(text) and round-trip decode(encode(text)) == text across tricky inputs (spaces, punctuation, contractions, numbers, Unicode/emoji).
Done when: generate.py runs with zero imports from torch or transformers.
6. Classic GPT-2 Gotchas (Watch Out!)
Conv1D weights are NOT transposed: Unlike nn.Linear (out, in), GPT-2 stores c_attn, c_proj, c_fc as (in, out). Compute x @ W + b directly.
LM head IS transposed: wte.weight is (50257, 768), so logits are x @ wte.T.
GELU variant matters: Use gelu_new (tanh approximation), not exact erf GELU, or logits will drift slightly.
LayerNorm variance: Use population variance (ddof=0, the NumPy default np.var(x, axis=-1, keepdims=True)) and eps = 1e-5.
Head reshape order matters: After c_attn, reshape (T, 3 * 768) → split into 3 × (T, 768) → reshape each to (T, 12, 64) → transpose to (12, T, 64). Getting this order wrong mixes features across heads.
Mask before softmax: Add -inf (or -1e9) to future positions (j > i) before softmax, never after.
Float32 everywhere: Keep activations in np.float32 so results match PyTorch closely without slow float64 promotion.
Context limit: Never pass len(token_ids) > 1024 or wpe[pos] will raise an index error.