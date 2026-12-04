"""Checks convert.py --checkpoint on a miniature checkpoint laid out like the
real one: bfloat16 safetensors shards, `model.language_model.` names, the
n-gram table split into shard_N tensors, the integer hashing buffers, a vision
tensor to skip.

The result must hold the same tensors, bit for bit, as converting the same
(bfloat16-rounded) weights through the fixture path, and the same config.

  test_convert.py <fixture_dir> <work_dir>
"""

import json
import pathlib
import struct
import subprocess
import sys

import numpy as np
import torch
from safetensors.torch import save_file

fixture, work = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
tools = pathlib.Path(__file__).resolve().parent.parent / "tools"
ck, fx = work / "checkpoint", work / "fixture"
ck.mkdir(parents=True, exist_ok=True)
fx.mkdir(parents=True, exist_ok=True)

cfg = dict(line.split("=", 1) for line in (fixture / "config.txt").read_text().splitlines())
blob = np.fromfile(fixture / "weights.bin", dtype=np.uint8)
tensors, integers = {}, {}
for line in (fixture / "weights.idx").read_text().splitlines():
    name, kind, shape, off = line.split()
    shape = [int(d) for d in shape.split("x")]
    if kind != "f32":
        arr = np.frombuffer(blob, dtype=np.int64, count=int(np.prod(shape)), offset=int(off)).reshape(shape)
        integers[name] = torch.from_numpy(arr.copy())
        continue
    arr = np.frombuffer(blob, dtype=np.float32, count=int(np.prod(shape)), offset=int(off)).reshape(shape)
    tensors[name] = torch.from_numpy(arr.copy()).to(torch.bfloat16)

# the fixture-path twin: the same bfloat16-rounded values, as float32
with open(fx / "weights.bin", "wb") as fb, open(fx / "weights.idx", "w") as fi:
    off = 0
    for name, t in tensors.items():
        arr = t.float().numpy()
        fb.write(arr.tobytes())
        fi.write(f"{name} f32 {'x'.join(map(str, arr.shape))} {off}\n")
        off += arr.nbytes
(fx / "config.txt").write_text((fixture / "config.txt").read_text())

# the checkpoint: real names, table in 4 shards, tensors spread over 3 files
SHARDS = 4
files = [{}, {}, {}]
for i, (name, t) in enumerate(tensors.items()):
    key = name if name == "lm_head.weight" else name.replace("model.", "model.language_model.", 1)
    if name.endswith("ngram_embedding.weight"):
        for s, part in enumerate(torch.chunk(t, SHARDS, dim=0)):
            files[s % 3][key.replace(".weight", f".shard_{s}.weight")] = part.contiguous()
    else:
        files[i % 3][key] = t
for name, t in integers.items():
    files[2][name.replace("model.", "model.language_model.", 1)] = t
assert len(integers) == 3, "the fixture should carry the three n-gram hashing buffers"
files[0]["model.visual.patch_embed.proj.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
files[1]["mtp.fc_hidden.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
weight_map = {}
for i, part in enumerate(files):
    fname = f"model-{i + 1:05d}-of-00003.safetensors"
    save_file(part, ck / fname)
    weight_map.update({k: fname for k in part})
(ck / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))

types = ["linear_attention" if ch == "L" else "full_attention" for ch in cfg["layer_types"]]
text_config = {
    "vocab_size": int(cfg["vocab_size"]), "hidden_size": int(cfg["hidden_size"]),
    "num_hidden_layers": int(cfg["num_layers"]), "num_attention_heads": int(cfg["num_heads"]),
    "num_key_value_heads": int(cfg["num_kv_heads"]), "head_dim": int(cfg["head_dim"]),
    "rope_parameters": {"rope_theta": int(cfg["rope_theta"]),
                        "partial_rotary_factor": int(cfg["rope_dim"]) / int(cfg["head_dim"])},
    "linear_conv_kernel_dim": int(cfg["lin_conv_kernel"]), "linear_key_head_dim": int(cfg["lin_key_head_dim"]),
    "linear_value_head_dim": int(cfg["lin_value_head_dim"]), "linear_num_key_heads": int(cfg["lin_key_heads"]),
    "linear_num_value_heads": int(cfg["lin_value_heads"]), "moe_intermediate_size": int(cfg["moe_inter"]),
    "shared_expert_intermediate_size": int(cfg["shared_inter"]), "num_experts": int(cfg["num_experts"]),
    "num_experts_per_tok": int(cfg["experts_per_tok"]), "hc_count": int(cfg["hc_count"]),
    "hc_lowrank": int(cfg["hc_lowrank"]), "ple_layer_ids": [int(cfg["ple_layer"]) + 1],
    "ple_embed_dim": int(cfg["ple_embed_dim"]), "ple_conv_kernel_size": int(cfg["ple_conv_kernel"]),
    "ngram_size": int(cfg["ngram_size"]), "heads_per_ngram": int(cfg["heads_per_ngram"]),
    "ngram_vocab_size_base": 1000, "make_ngram_vocab_size_divisible_by": 128,
    "indexer_n_heads": int(cfg["idx_heads"]), "indexer_head_dim": int(cfg["idx_head_dim"]),
    "indexer_budget": int(cfg["idx_budget"]), "indexer_compress_ratio": int(cfg["idx_ratio"]),
    "eos_token_id": int(cfg["eos"]), "rms_norm_eps": float(cfg["rms_eps"]), "layer_types": types,
}
(ck / "config.json").write_text(json.dumps({"text_config": text_config}))

py = sys.executable
subprocess.run([py, tools / "convert.py", "--checkpoint", ck, work / "from_checkpoint.q4w"], check=True,
               stdout=subprocess.DEVNULL)
subprocess.run([py, tools / "convert.py", "--fixture", fx, work / "from_fixture.q4w"], check=True)


def read_q4w(path):
    raw = pathlib.Path(path).read_bytes()
    magic, version, count, _, cfg_off, cfg_len, dir_off = struct.unpack_from("<4sIIIQQQ", raw)
    assert magic == b"Q4W1" and version == 1
    config = dict(line.split("=", 1) for line in raw[cfg_off : cfg_off + cfg_len].decode().splitlines())
    out = {}
    for i in range(count):
        name, kind, ndim, *rest = struct.unpack_from("<160sII4QQQ", raw, dir_off + 224 * i)
        dims, data, scale = rest[:ndim], rest[4], rest[5]
        n = int(np.prod(dims))
        rows = n // dims[-1]
        body = raw[data : data + (n if kind == 1 else 4 * n)]
        out[name.rstrip(b"\0").decode()] = (kind, tuple(dims), body, raw[scale : scale + 4 * rows] if kind == 1 else b"")
    return config, out


config_a, a = read_q4w(work / "from_checkpoint.q4w")
config_b, b = read_q4w(work / "from_fixture.q4w")
config_a.pop("ngram_rows", None)
problems = []
if set(a) != set(b):
    problems.append(f"tensor names differ: {sorted(set(a) ^ set(b))[:6]}")
problems += [f"tensor differs: {name}" for name in set(a) & set(b) if a[name] != b[name]]
for key in config_b:
    if key not in config_a or (config_a[key] != config_b[key] and float(config_a[key]) != float(config_b[key])):
        problems.append(f"config differs: {key}: {config_a.get(key)} vs {config_b[key]}")
print(f"{len(a)} tensors from the checkpoint path, {len(b)} from the fixture path, {len(problems)} problems")
for line in problems[:10]:
    print(" ", line)
print("PASS" if not problems else "FAIL")
sys.exit(bool(problems))
