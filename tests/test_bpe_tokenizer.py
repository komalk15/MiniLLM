"""Check the pure-Python BPE tokenizer against the Hugging Face GPT-2 tokenizer.

Run: python/venv/bin/python tests/test_bpe_tokenizer.py
(transformers is used here only as the reference answer.)
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from transformers import GPT2Tokenizer

from python.bpe_tokenizer import BPETokenizer

MODEL_DIR = ROOT_DIR / "weights" / "gpt2"

CASES = [
    "",
    "Hello, how are you?",
    "The future of AI is",
    "  leading spaces",
    "trailing spaces   ",
    "multiple   spaces   between",
    "tabs\tand\nnew\n\nlines\r\n",
    "I don't, you're, we've, they'll, she'd, I'm, it's",
    "DON'T SHOUT (uppercase contractions don't merge the same)",
    "Numbers: 0 7 42 1024 3.14159 1,000,000 2026-12-28",
    "Punctuation!!! ??? ... --- ;;; :) <html> {json: [1, 2]}",
    "email@example.com https://example.com/path?q=1&x=2",
    "def f(x):\n    return x ** 2  # code\n",
    "Emoji 🤖🚀👍🏽 and flags 🇳🇵🇮🇳",
    "café naïve résumé Straße",
    "नमस्ते दुनिया",
    "日本語のテキスト 中文 한국어",
    "Привет, мир! مرحبا",
    "zero\u200bwidth and non\u00a0breaking space",
    "a" * 300,
    "Ġ is a GPT-2 byte character, Ċ too",
    "unknown words: Supercalifragilisticexpialidocious antidisestablishmentarianism",
    "end of text <|endoftext|> next document",
    "<|endoftext|><|endoftext|>",
]


def main():
    ours = BPETokenizer(MODEL_DIR)
    hf = GPT2Tokenizer.from_pretrained(MODEL_DIR, local_files_only=True)

    failures = 0
    for text in CASES:
        expected = hf.encode(text)
        got = ours.encode(text)
        round_trip = ours.decode(got)

        ok_ids = got == expected
        ok_round = round_trip == text
        ok_hf_decode = round_trip == hf.decode(expected, clean_up_tokenization_spaces=False)

        if not (ok_ids and ok_round and ok_hf_decode):
            failures += 1
            print(f"FAIL {text[:60]!r}")
            if not ok_ids:
                print(f"   expected ids: {expected[:30]}")
                print(f"   got ids:      {got[:30]}")
            if not ok_round:
                print(f"   round trip:   {round_trip[:60]!r}")
            if not ok_hf_decode:
                print("   decode differs from HF decode")

    # every single token id must decode the same way as HF (bytes level)
    bad_ids = [
        i for i in range(len(ours.decoder))
        if ours.decode([i]) != hf.decode([i], clean_up_tokenization_spaces=False)
    ]
    if bad_ids:
        failures += 1
        print(f"FAIL single-token decode for {len(bad_ids)} ids, e.g. {bad_ids[:10]}")

    total = len(CASES) + 1
    print(f"\n{total - failures}/{total} checks passed "
          f"({len(CASES)} texts + all {len(ours.decoder)} single-token decodes)")
    assert failures == 0


if __name__ == "__main__":
    main()
