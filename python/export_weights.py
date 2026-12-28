
import json
import os
import torch
import numpy as np
from transformers import GPT2LMHeadModel

# 1. Load pretrained GPT-2
print("Loading GPT-2...")

model = GPT2LMHeadModel.from_pretrained(
    "openai-community/gpt2"
)

model.eval()

# 2. Get all pretrained weights
state_dict = model.state_dict()

# 3. Create output directory
output_dir = "../weights/gpt2"
os.makedirs(output_dir, exist_ok=True)

metadata = {}

print("\nExporting tensors...\n")

# 4. Export each tensor
for name, tensor in state_dict.items():

    # Move tensor to CPU and convert to float32
    array = tensor.detach().cpu().numpy().astype(np.float32)

    # Create a safe filename
    filename = name.replace(".", "_") + ".bin"

    filepath = os.path.join(output_dir, filename)

    # Save raw binary data
    array.tofile(filepath)

    # Store tensor information
    metadata[name] = {
        "filename": filename,
        "shape": list(array.shape),
        "dtype": "float32",
        "num_elements": int(array.size)
    }

    print(f"Exported: {name} | Shape: {array.shape}")

# 5. Save metadata
metadata_path = os.path.join(output_dir, "metadata.json")

with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=4)

print("\n========== EXPORT COMPLETE ==========")
print(f"Total tensors exported: {len(metadata)}")
print(f"Output directory: {output_dir}")
