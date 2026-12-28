from pathlib import Path
from transformers import GPT2LMHeadModel

model_dir = Path(__file__).resolve().parent.parent / "weights" / "gpt2"
model = GPT2LMHeadModel.from_pretrained(model_dir, local_files_only=True)

model.eval()

state_dict = model.state_dict()

print("Total parameters:",
      sum(p.numel() for p in model.parameters()))

print("\nTensor names and shapes:")

for name, tensor in state_dict.items():
    print(name, tensor.shape)