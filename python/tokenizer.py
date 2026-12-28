
from pathlib import Path

from transformers import GPT2Tokenizer

MODEL_DIR = Path(__file__).resolve().parent.parent / "weights" / "gpt2"

# Load GPT-2 tokenizer locally
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_DIR, local_files_only=True)


def encode(text):
    return tokenizer.encode(text)


def decode(token_ids):
    return tokenizer.decode(token_ids)


if __name__ == "__main__":
    # Test
    text = "Hello, how are you?"

    token_ids = encode(text)

    print("Original text:", text)
    print("Token IDs:", token_ids)

    decoded_text = decode(token_ids)

    print("Decoded text:", decoded_text)
