import json

class GPT2Config:

    def __init__(self, config):
        self.vocab_size = config["vocab_size"]
        self.n_positions = config["n_positions"]
        self.n_embd = config["n_embd"]
        self.n_layer = config["n_layer"]
        self.n_head = config["n_head"]
        self.head_dim = self.n_embd // self.n_head
        self.layer_norm_epsilon = config.get("layer_norm_epsilon", 1e-5)
        self.eos_token_id = config.get("eos_token_id", 50256)
        

        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )

    @classmethod
    def from_json(cls, path):
        with open(path, "r") as f:
            config = json.load(f)

        return cls(config)