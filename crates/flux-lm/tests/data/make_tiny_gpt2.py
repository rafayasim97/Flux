"""Makes a tiny GPT-2 test model, and the scores it should give.

The reference below follows Hugging Face's GPT-2, written in plain numpy so
it shares no code with Flux. Needs numpy and safetensors. Run it from the
repository root:

    python crates/flux-lm/tests/data/make_tiny_gpt2.py
"""

import json
import os
import sys

import numpy as np
from safetensors.numpy import save_file


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def norm(x, gain, bias):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + 1e-5) * gain + bias


def forward(weights, ids, heads):
    """Scores for every next token, at every position."""
    t = {k: v.astype(np.float64) for k, v in weights.items()}
    n = len(ids)
    x = t["wte.weight"][ids] + t["wpe.weight"][:n]
    width = x.shape[1]
    hd = width // heads
    mask = np.triu(np.full((n, n), -np.inf), 1)
    i = 0
    while f"h.{i}.ln_1.weight" in t:
        p = f"h.{i}."
        h = norm(x, t[p + "ln_1.weight"], t[p + "ln_1.bias"])
        qkv = h @ t[p + "attn.c_attn.weight"] + t[p + "attn.c_attn.bias"]
        q, k, v = (a.reshape(n, heads, hd).transpose(1, 0, 2) for a in np.split(qkv, 3, axis=-1))
        s = q @ k.transpose(0, 2, 1) / np.sqrt(hd) + mask
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        a = (s @ v).transpose(1, 0, 2).reshape(n, width)
        x = x + a @ t[p + "attn.c_proj.weight"] + t[p + "attn.c_proj.bias"]
        h = norm(x, t[p + "ln_2.weight"], t[p + "ln_2.bias"])
        h = gelu(h @ t[p + "mlp.c_fc.weight"] + t[p + "mlp.c_fc.bias"])
        x = x + h @ t[p + "mlp.c_proj.weight"] + t[p + "mlp.c_proj.bias"]
        i += 1
    return norm(x, t["ln_f.weight"], t["ln_f.bias"]) @ t["wte.weight"].T


def random_gpt2(vocab, context, width, layers, spread, seed=0):
    rng = np.random.default_rng(seed)

    def r(*shape, scale=spread):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    t = {
        "wte.weight": r(vocab, width),
        "wpe.weight": r(context, width),
        "ln_f.weight": 1 + r(width, scale=0.1),
        "ln_f.bias": r(width, scale=0.1),
    }
    mask = np.tril(np.ones((context, context), np.float32)).reshape(1, 1, context, context)
    for i in range(layers):
        p = f"h.{i}."
        t[p + "ln_1.weight"] = 1 + r(width, scale=0.1)
        t[p + "ln_1.bias"] = r(width, scale=0.1)
        t[p + "attn.bias"] = mask
        t[p + "attn.c_attn.weight"] = r(width, 3 * width)
        t[p + "attn.c_attn.bias"] = r(3 * width, scale=0.1)
        t[p + "attn.c_proj.weight"] = r(width, width)
        t[p + "attn.c_proj.bias"] = r(width, scale=0.1)
        t[p + "ln_2.weight"] = 1 + r(width, scale=0.1)
        t[p + "ln_2.bias"] = r(width, scale=0.1)
        t[p + "mlp.c_fc.weight"] = r(width, 4 * width)
        t[p + "mlp.c_fc.bias"] = r(4 * width, scale=0.1)
        t[p + "mlp.c_proj.weight"] = r(4 * width, width)
        t[p + "mlp.c_proj.bias"] = r(width, scale=0.1)
    return t


def write(folder, weights, heads, ids):
    os.makedirs(folder, exist_ok=True)
    save_file(weights, os.path.join(folder, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump({"n_head": heads}, f)
    with open(os.path.join(folder, "expected.json"), "w") as f:
        json.dump({"ids": ids, "scores": forward(weights, ids, heads).tolist()}, f)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Full GPT-2 small size, for a one-off check: make_tiny_gpt2.py <folder>
        write(sys.argv[1], random_gpt2(50257, 1024, 768, 12, 0.02), 12, [464, 2068, 7586, 21831, 18045, 625, 262, 16931, 3290, 13])
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        write(os.path.join(here, "tiny-gpt2"), random_gpt2(20, 8, 8, 2, 0.5), 2, [3, 1, 4, 1, 5, 9, 2, 6])
