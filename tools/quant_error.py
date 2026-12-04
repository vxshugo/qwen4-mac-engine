"""Measure what int8 rows cost on a sample of the real weights.

  quant_error.py <checkpoint dir, real or sparse stand-in> [repo]

For a few tensors of every kind, downloads about 16 MB from the middle of the
tensor (whole rows) and reports, for the converter's scheme (one scale per row,
scale = largest |w| / 127):

  rel err   ||W - Q|| / ||W|| over the sample: the relative error this adds to W x for a random x
  p99 row   the same per row, 99th percentile
  peak/rms  median over rows of largest |w| / rms(w); high values waste levels
  clipped   rel err if each row's scale were instead chosen to minimise its squared error
"""

import json
import pathlib
import struct
import sys
import urllib.request

import numpy as np

root = pathlib.Path(sys.argv[1])
repo = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen4-35B-A3B"
where = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
SAMPLE = 16 << 20

PICK = [
    "model.language_model.embed_tokens.weight",
    "lm_head.weight",
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_60.weight",
    "model.language_model.layers.2.mlp.experts.gate_up_proj",
    "model.language_model.layers.21.mlp.experts.gate_up_proj",
    "model.language_model.layers.21.mlp.experts.down_proj",
    "model.language_model.layers.38.mlp.experts.down_proj",
    "model.language_model.layers.20.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.20.linear_attn.out_proj.weight",
    "model.language_model.layers.19.self_attn.q_proj.weight",
    "model.language_model.layers.19.self_attn.o_proj.weight",
    "model.language_model.layers.21.mlp.gate.weight",
    "model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_down.weight",
]


def sample(key):
    name = where[key]
    with open(root / name, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        info = json.loads(f.read(size))[key]
    if info["dtype"] != "BF16":
        raise ValueError(f"{key}: {info['dtype']}")
    cols = info["shape"][-1]
    rows = int(np.prod(info["shape"])) // cols
    take = max(1, min(rows, SAMPLE // (2 * cols)))
    first = 8 + size + info["data_offsets"][0] + (rows - take) // 2 * cols * 2
    req = urllib.request.Request(
        f"https://huggingface.co/{repo}/resolve/main/{name}",
        headers={"Range": f"bytes={first}-{first + take * cols * 2 - 1}"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        raw = np.frombuffer(r.read(), dtype=np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(take, cols).astype(np.float64), info["shape"]


def rounded(w, scale):
    return np.clip(np.rint(w / scale[:, None]), -127, 127) * scale[:, None]


print(f"{'tensor':58s} {'shape':20s} rows  rel err  p99 row  peak/rms  clipped")
for key in PICK:
    w, shape = sample(key)
    w = w[np.abs(w).max(axis=1) > 0]
    peak = np.abs(w).max(axis=1)
    norm = np.sqrt((w**2).sum(axis=1))
    err = w - rounded(w, peak / 127)
    row_err = np.sqrt((err**2).sum(axis=1)) / norm
    best = (err**2).sum(axis=1)
    for frac in np.linspace(0.3, 0.95, 14):
        e = ((w - rounded(w, peak * frac / 127)) ** 2).sum(axis=1)
        best = np.minimum(best, e)
    rms = norm / np.sqrt(w.shape[1])
    short = key.replace("model.language_model.", "").replace("ple.ple_embedding.ngram_embedding", "ngram")
    print(
        f"{short:58s} {str(shape):20s} {len(w):5d} {100 * np.sqrt((err**2).sum() / (w**2).sum()):6.2f}% "
        f"{100 * np.percentile(row_err, 99):6.2f}%  {np.median(peak / rms):7.1f}  {100 * np.sqrt(best.sum() / (w**2).sum()):6.2f}%",
        flush=True,
    )
