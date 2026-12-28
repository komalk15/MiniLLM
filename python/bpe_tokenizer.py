"""Pure-Python GPT-2 byte-level BPE tokenizer.

Uses only weights/gpt2/vocab.json and weights/gpt2/merges.txt.
No transformers / tokenizers library.

encode(text):
  1. split text into chunks with GPT-2's regex (words, numbers, punctuation, spaces)
  2. turn each chunk's UTF-8 bytes into printable characters (byte -> unicode map)
  3. repeatedly merge the adjacent pair with the best (lowest) merge rank
  4. look up each resulting piece in vocab.json -> token id
decode(ids): the reverse: id -> piece -> bytes -> UTF-8 text
"""

import json
from functools import lru_cache
from pathlib import Path

import regex  # supports \p{L} (any letter) and \p{N} (any number); built-in `re` does not

MODEL_DIR = Path(__file__).resolve().parent.parent / "weights" / "gpt2"

# GPT-2's pre-tokenizer pattern. Alternatives, tried left to right:
#   's 't 're 've 'm 'll 'd   English contractions
#   ' ?\p{L}+'                a word, with its leading space
#   ' ?\p{N}+'                a number, with its leading space
#   ' ?[^\s\p{L}\p{N}]+'      punctuation / symbols, with its leading space
#   '\s+(?!\S)'               whitespace, except the last space before a word
#   '\s+'                     any remaining whitespace
GPT2_SPLIT_PATTERN = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

SPECIAL_TOKENS = {"<|endoftext|>": 50256}


def bytes_to_unicode():
    """Map each of the 256 byte values to a printable unicode character.

    Printable bytes ('!'..'~', '¡'..'¬', '®'..'ÿ') map to themselves.
    The rest (space, newline, control bytes, ...) map to chr(256), chr(257), ...
    That is why a space shows up as 'Ġ' (chr(288)) and a newline as 'Ċ'.
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    byte_values = printable[:]
    chars = printable[:]
    n = 0
    for b in range(256):
        if b not in byte_values:
            byte_values.append(b)
            chars.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(byte_values, chars)}


class BPETokenizer:
    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)

        with open(model_dir / "vocab.json", encoding="utf-8") as f:
            self.encoder = json.load(f)  # piece (str) -> id
        self.decoder = {i: piece for piece, i in self.encoder.items()}  # id -> piece

        # merges.txt: first line is "#version: 0.2", then one "a b" pair per line.
        # Earlier line = higher priority = lower rank.
        with open(model_dir / "merges.txt", encoding="utf-8") as f:
            lines = f.read().split("\n")[1:]
        merges = [tuple(line.split()) for line in lines if line.strip()]
        self.bpe_ranks = {pair: rank for rank, pair in enumerate(merges)}

        self.byte_encoder = bytes_to_unicode()  # byte -> char
        self.byte_decoder = {c: b for b, c in self.byte_encoder.items()}  # char -> byte

        self.pattern = regex.compile(GPT2_SPLIT_PATTERN)
        self.special_pattern = regex.compile(
            "(" + "|".join(regex.escape(s) for s in SPECIAL_TOKENS) + ")"
        )

        # Cache: the same chunk (e.g. " the") is merged once, then looked up.
        self._bpe = lru_cache(maxsize=100_000)(self._bpe_uncached)

    # ---------- BPE merging ----------

    def _bpe_uncached(self, chunk):
        """Merge one chunk's characters into vocab pieces. Returns a tuple of pieces.

        Example: 'Ġuncertain' -> ('Ġuncertain',)   (one token)
                 'Ġtokenizer' -> ('Ġtoken', 'izer')
        """
        parts = list(chunk)  # start from single characters
        while len(parts) > 1:
            # among all adjacent pairs, find the one with the lowest merge rank
            pairs = zip(parts, parts[1:])
            best = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if best not in self.bpe_ranks:
                break  # no pair can be merged any more

            # merge every occurrence of `best`, left to right
            first, second = best
            merged = []
            i = 0
            while i < len(parts):
                if i < len(parts) - 1 and parts[i] == first and parts[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        return tuple(parts)

    # ---------- public API ----------

    def encode_ordinary(self, text):
        """Encode text, treating '<|endoftext|>' as normal characters."""
        ids = []
        for chunk in self.pattern.findall(text):
            mapped = "".join(self.byte_encoder[b] for b in chunk.encode("utf-8"))
            ids.extend(self.encoder[piece] for piece in self._bpe(mapped))
        return ids

    def encode(self, text):
        """Encode text to token ids. '<|endoftext|>' becomes id 50256."""
        ids = []
        for part in self.special_pattern.split(text):
            if part in SPECIAL_TOKENS:
                ids.append(SPECIAL_TOKENS[part])
            elif part:
                ids.extend(self.encode_ordinary(part))
        return ids

    def decode_bytes(self, ids):
        """Token ids -> raw UTF-8 bytes (may end in the middle of a character)."""
        text = "".join(self.decoder[i] for i in ids)
        return bytes(self.byte_decoder[c] for c in text)

    def decode(self, ids):
        """Token ids -> text. Broken UTF-8 (a split emoji) becomes '\ufffd'."""
        return self.decode_bytes(ids).decode("utf-8", errors="replace")


_default = None


def _get_default():
    global _default
    if _default is None:
        _default = BPETokenizer()
    return _default


def encode(text):
    return _get_default().encode(text)


def decode(token_ids):
    return _get_default().decode(token_ids)


if __name__ == "__main__":
    tok = BPETokenizer()
    for text in ["Hello, how are you?", "The future of AI is", "I don't know 🤖!"]:
        ids = tok.encode(text)
        pieces = [tok.decoder[i] for i in ids]
        print(f"{text!r}\n  ids:    {ids}\n  pieces: {pieces}\n  decode: {tok.decode(ids)!r}\n")
