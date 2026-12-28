"""Generate text with the NumPy GPT-2 engine.

Example:
    python python/generate.py --prompt "The future of AI is" --max-new-tokens 30
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from python.model import GPT2
from python.sampler import sample_token
from python.bpe_tokenizer import decode, encode  # our own BPE tokenizer (Phase 6)


def generate(model, prompt_ids, max_new_tokens, temperature, top_k, top_p, rng,
             on_token=None, use_cache=True):
    """Autoregressive loop.

    use_cache=True : prefill the prompt once, then run 1 token per step (KV cache).
    use_cache=False: re-run the full sequence every step (slow baseline).
    """
    ids = list(prompt_ids)
    cfg = model.cfg
    cache = model.new_cache() if use_cache else None

    if len(ids) > cfg.n_positions:
        raise ValueError(f"Prompt has {len(ids)} tokens; max is {cfg.n_positions}")

    # Prefill: process the whole prompt (fills the cache if there is one).
    logits = model.forward(ids, cache)[-1]

    for _ in range(max_new_tokens):
        next_id = sample_token(logits, temperature, top_k, top_p, rng)
        if next_id == cfg.eos_token_id:
            break
        ids.append(next_id)
        if on_token:
            on_token(next_id)
        if len(ids) >= cfg.n_positions:
            break
        # Decode: with a cache, only the new token goes through the model.
        logits = model.forward([next_id], cache)[-1] if use_cache else model.forward(ids)[-1]

    return ids[len(prompt_ids):]


def main():
    ap = argparse.ArgumentParser(description="GPT-2 text generation (NumPy)")
    ap.add_argument("--prompt", default="The future of AI is")
    ap.add_argument("--max-new-tokens", type=int, default=30)
    ap.add_argument("--temperature", type=float, default=1.0, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-cache", action="store_true", help="disable the KV cache (baseline)")
    args = ap.parse_args()

    model = GPT2.from_dir(ROOT_DIR / "weights" / "gpt2")
    rng = np.random.default_rng(args.seed)
    prompt_ids = encode(args.prompt)

    # Stream text as it is produced. Decode the whole output each time so
    # multi-byte characters split across tokens print correctly. If the text
    # ends in '\ufffd', a character (e.g. an emoji) is only half generated:
    # wait for the next token before printing it.
    out_ids, printed = [], ""

    def on_token(tok):
        nonlocal printed
        out_ids.append(tok)
        text = decode(out_ids)
        if text.endswith("\ufffd"):
            return
        sys.stdout.write(text[len(printed):])
        sys.stdout.flush()
        printed = text

    sys.stdout.write(args.prompt)
    sys.stdout.flush()

    start = time.perf_counter()
    new_ids = generate(model, prompt_ids, args.max_new_tokens,
                       args.temperature, args.top_k, args.top_p, rng, on_token,
                       use_cache=not args.no_cache)
    elapsed = time.perf_counter() - start

    n = len(new_ids)
    mode = "no cache" if args.no_cache else "KV cache"
    print(f"\n\n[{mode}: {n} tokens in {elapsed:.2f}s | {n / elapsed if elapsed else 0:.2f} tok/s]")


if __name__ == "__main__":
    main()
