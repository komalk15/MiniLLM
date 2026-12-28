from safetensors import safe_open

def load_weights(path):

    weights = {}

    with safe_open(path, framework="np") as f:

        for key in f.keys():

            if key.endswith(".attn.bias"):
                continue

            weights[key] = f.get_tensor(key)

    return weights