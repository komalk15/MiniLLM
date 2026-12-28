
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "weights" / "gpt2"
REF_DIR = ROOT_DIR / "tests" / "reference"

# Load GPT-2 locally
print("Loading GPT-2...")

model = GPT2LMHeadModel.from_pretrained(MODEL_DIR, local_files_only=True)

tokenizer = GPT2Tokenizer.from_pretrained(MODEL_DIR, local_files_only=True)

model.eval()

# Input prompt
prompt = "The future of AI is"

# Convert text into token IDs
input_ids = tokenizer.encode(
    prompt,
    return_tensors="pt"
)

print("\nInput prompt:", prompt)
print("Input token IDs:", input_ids.tolist())

# Run forward pass
with torch.no_grad():
    outputs = model(input_ids)

# Get logits for the final input token
logits = outputs.logits[0, -1, :]

# Convert logits into probabilities
probabilities = torch.softmax(logits, dim=-1)

# Find the most likely next token
next_token_id = torch.argmax(probabilities).item()

next_token = tokenizer.decode([next_token_id])

print("\nNext token ID:", next_token_id)
print("Predicted next token:", repr(next_token))

# Save reference outputs
REF_DIR.mkdir(parents=True, exist_ok=True)

np.save(
    REF_DIR / "input_ids.npy",
    input_ids.numpy()
)

np.save(
    REF_DIR / "logits.npy",
    logits.numpy()
)

print("\nReference outputs saved successfully!")
print("Logits shape:", logits.shape)
