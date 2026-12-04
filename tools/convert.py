"""Convert Qwen4-MoE text weights to the engine's .q4w file.

  convert.py --fixture tests/fixtures/tiny out.q4w            tiny fixture, int8
  convert.py --fixture tests/fixtures/tiny out.q4w --float    tiny fixture, float32
  convert.py --checkpoint /path/to/Qwen4-35B-A3B out.q4w      real checkpoint, int8
  ... --sparse                                                leave all-zero blocks as holes (layout tests)

File layout, little-endian:

  header, 64 bytes:  "Q4W1", u32 version=1, u32 tensor count, u32 0,
                     u64 config offset, u64 config length, u64 directory offset, zero padding
  config:            the key=value text the engine reads its constants from
  directory:         one 224-byte entry per tensor:
                     char name[160], u32 kind, u32 ndim, u64 dim[4], u64 data offset, u64 scale offset
  data:              each block starts on a 64-byte boundary

Kinds:
  0  float32, as is
  1  int8 rows: the tensor is viewed as [rows, cols] with cols = last dimension;
     each row is stored as int8 with one float32 scale, value = scale[row] * int8.
     The scales are a separate block of `rows` float32.

Only matrices are quantised. Norm weights, convolution kernels and the other
small vectors stay float32: they are a rounding error in size.

The vision tower and the MTP head of the real checkpoint are skipped.
"""

import argparse
import json
import pathlib
import re
import struct

import numpy as np

KIND_F32, KIND_I8 = 0, 1
ENTRY = struct.Struct("<160sII4QQQ8x")
CHUNK_ROWS = 1 << 16


def is_matrix(name, shape):
    return len(shape) >= 2 and not name.endswith("conv1d.weight")


def quantise_rows(rows):
    """rows: float32 [n, cols] -> (int8 [n, cols], float32 scale [n])."""
    peak = np.abs(rows).max(axis=1)
    scale = np.where(peak > 0, peak / 127.0, 1.0).astype(np.float32)
    q = np.rint(rows / scale[:, None]).clip(-127, 127).astype(np.int8)
    return q, scale


class Writer:
    def __init__(self, path, config_text, sparse=False):
        self.sparse = sparse
        self.f = open(path, "wb")
        self.entries = []
        self.f.write(b"\0" * 64)
        self.config = config_text.encode()
        self.config_off = self.f.tell()
        self.f.write(self.config)

    def _write(self, arr):
        if self.sparse and not arr.any():
            self.f.seek(arr.nbytes, 1)  # a hole reads back as zeros
        else:
            self.f.write(arr.tobytes())

    def _align(self):
        pad = -self.f.tell() % 64
        self.f.write(b"\0" * pad)
        return self.f.tell()

    def add(self, name, shape, chunks, quantise):
        """chunks: iterable of float32 arrays that concatenate, along the first
        axis, to a tensor of `shape`."""
        shape = list(shape) or [1]
        cols = shape[-1]
        data_off = self._align()
        scales = []
        for chunk in chunks:
            chunk = np.ascontiguousarray(chunk, dtype=np.float32)
            if quantise:
                q, scale = quantise_rows(chunk.reshape(-1, cols))
                self._write(q)
                scales.append(scale)
            else:
                self._write(chunk)
        scale_off = 0
        if quantise:
            scale_off = self._align()
            self.f.write(np.concatenate(scales).tobytes())
        expected = int(np.prod(shape)) * (1 if quantise else 4)
        end = scale_off if quantise else self.f.tell()
        if end - data_off < expected or end - data_off >= expected + 64:
            raise ValueError(f"{name}: wrote {end - data_off} bytes, expected {expected}")
        dims = shape + [0] * (4 - len(shape))
        self.entries.append(
            ENTRY.pack(name.encode(), KIND_I8 if quantise else KIND_F32, len(shape), *dims, data_off, scale_off)
        )

    def close(self):
        dir_off = self._align()
        for entry in self.entries:
            self.f.write(entry)
        self.f.seek(0)
        header = struct.pack(
            "<4sIIIQQQ", b"Q4W1", 1, len(self.entries), 0, self.config_off, len(self.config), dir_off
        )
        self.f.write(header)
        self.f.close()


# ------------------------------------------------------------------ fixture


def convert_fixture(src, out, as_float):
    src = pathlib.Path(src)
    blob = np.memmap(src / "weights.bin", dtype=np.uint8, mode="r")
    writer = Writer(out, (src / "config.txt").read_text())
    for line in (src / "weights.idx").read_text().splitlines():
        name, kind, shape, off = line.split()
        if kind != "f32":
            continue  # integer buffers are reproduced from the config
        shape = [int(d) for d in shape.split("x")]
        count = int(np.prod(shape))
        arr = np.frombuffer(blob, dtype=np.float32, count=count, offset=int(off)).reshape(shape)
        writer.add(name, shape, [arr], quantise=is_matrix(name, shape) and not as_float)
    writer.close()


# --------------------------------------------------------------- checkpoint

SHARD = re.compile(r"(.*ngram_embedding)\.shard_(\d+)\.weight$")
DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}
# Integer buffers of the n-gram embedding and the config key each one must agree with.
INT_BUFFERS = {
    "layer_multipliers": "ngram_multipliers",
    "ngram_heads_offsets": "ngram_head_offsets",
    "ngram_heads_vocab_sizes": "ngram_head_sizes",
}


class Checkpoint:
    """Reads tensors straight out of the safetensors shards, in row chunks."""

    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.where = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.headers = {}

    def _header(self, filename):
        if filename not in self.headers:
            with open(self.root / filename, "rb") as f:
                (size,) = struct.unpack("<Q", f.read(8))
                self.headers[filename] = (json.loads(f.read(size)), 8 + size)
        return self.headers[filename]

    def shape(self, key):
        return self._header(self.where[key])[0][key]["shape"]

    def dtype(self, key):
        return self._header(self.where[key])[0][key]["dtype"]

    def integers(self, key):
        filename = self.where[key]
        header, base = self._header(filename)
        info = header[key]
        if info["dtype"] != "I64":
            raise ValueError(f"{key}: unexpected dtype {info['dtype']}")
        count = int(np.prod(info["shape"] or [1]))
        return np.fromfile(self.root / filename, dtype="<i8", count=count, offset=base + info["data_offsets"][0])

    def rows(self, key):
        """Yields float32 chunks of the tensor, split along the first axis."""
        filename = self.where[key]
        header, base = self._header(filename)
        info = header[key]
        dtype = DTYPES[info["dtype"]]
        shape = info["shape"] or [1]
        raw = np.memmap(self.root / filename, dtype=dtype, mode="r", offset=base + info["data_offsets"][0], shape=tuple(shape))
        step = max(1, CHUNK_ROWS // max(1, int(np.prod(shape[1:-1]))))
        for start in range(0, shape[0], step):
            part = np.asarray(raw[start : start + step])
            if info["dtype"] == "BF16":  # bfloat16 is the top half of a float32
                part = (part.astype(np.uint32) << 16).view(np.float32)
            yield part.astype(np.float32, copy=False)


def checkpoint_config(root):
    cfg = json.loads((pathlib.Path(root) / "config.json").read_text())
    t = cfg.get("text_config", cfg)
    rope = t["rope_parameters"]
    eos = t["eos_token_id"][0] if isinstance(t["eos_token_id"], list) else t["eos_token_id"]
    if len(t["ple_layer_ids"]) != 1:
        raise ValueError("the engine supports exactly one PLE layer")
    values = {
        "vocab_size": t["vocab_size"],
        "hidden_size": t["hidden_size"],
        "num_layers": t["num_hidden_layers"],
        "num_heads": t["num_attention_heads"],
        "num_kv_heads": t["num_key_value_heads"],
        "head_dim": t["head_dim"],
        "rope_dim": int(t["head_dim"] * rope.get("partial_rotary_factor", 1.0)),
        "rope_theta": rope["rope_theta"],
        "lin_conv_kernel": t["linear_conv_kernel_dim"],
        "lin_key_head_dim": t["linear_key_head_dim"],
        "lin_value_head_dim": t["linear_value_head_dim"],
        "lin_key_heads": t["linear_num_key_heads"],
        "lin_value_heads": t["linear_num_value_heads"],
        "moe_inter": t["moe_intermediate_size"],
        "shared_inter": t["shared_expert_intermediate_size"],
        "num_experts": t["num_experts"],
        "experts_per_tok": t["num_experts_per_tok"],
        "norm_topk_prob": int(t.get("norm_topk_prob", True)),
        "hc_count": t["hc_count"],
        "hc_lowrank": t["hc_lowrank"],
        "ple_layer": t["ple_layer_ids"][0] - 1,
        "ple_embed_dim": t["ple_embed_dim"],
        "ple_conv_kernel": t["ple_conv_kernel_size"],
        "ngram_size": t["ngram_size"],
        "heads_per_ngram": t["heads_per_ngram"],
        "idx_heads": t["indexer_n_heads"],
        "idx_head_dim": t["indexer_head_dim"],
        "idx_budget": t["indexer_budget"],
        "idx_ratio": t["indexer_compress_ratio"],
        "eos": eos,
        "rms_eps": t["rms_norm_eps"],
        "layer_types": "".join("L" if x == "linear_attention" else "A" for x in t["layer_types"]),
    }
    # The hashing constants are derived exactly as the reference model derives them.
    from ngram_consts import ngram_constants

    values.update(ngram_constants(t, seed=t.get("seed", 1234)))
    return "".join(f"{k}={v}\n" for k, v in values.items())


def convert_checkpoint(src, out, sparse=False):
    ck = Checkpoint(src)
    config_text = checkpoint_config(src)
    derived = dict(line.split("=", 1) for line in config_text.splitlines())
    shards = {}
    plain = []
    for key in ck.where:
        if not (key.startswith("model.language_model.") or key == "lm_head.weight"):
            continue  # vision tower, MTP head
        if ck.dtype(key) not in ("BF16", "F16", "F32"):
            # The engine takes these constants from the config; they must be the ones the model was trained with.
            config_key = INT_BUFFERS.get(key.rsplit(".", 1)[-1])
            if config_key is None:
                raise ValueError(f"{key}: integer tensor the engine does not know")
            stored = ",".join(str(int(v) & 0xFFFFFFFFFFFFFFFF) for v in ck.integers(key))
            if stored != derived[config_key]:
                raise ValueError(f"{key}: checkpoint has {stored}, config gives {derived[config_key]}")
            print(key, "matches the derived", config_key, flush=True)
            continue
        m = SHARD.match(key)
        if m:
            shards.setdefault(m.group(1), {})[int(m.group(2))] = key
        else:
            plain.append(key)
    writer = Writer(out, config_text, sparse)
    for key in plain:
        name = key.replace("model.language_model.", "model.")
        shape = ck.shape(key)
        writer.add(name, shape, ck.rows(key), quantise=is_matrix(name, shape))
        print(name, shape, flush=True)
    for prefix, parts in shards.items():
        keys = [parts[i] for i in range(len(parts))]  # the reference concatenates them in order
        cols = ck.shape(keys[0])[1]
        total = sum(ck.shape(k)[0] for k in keys)
        name = prefix.replace("model.language_model.", "model.") + ".weight"
        writer.add(name, [total, cols], (chunk for k in keys for chunk in ck.rows(k)), quantise=True)
        print(name, [total, cols], f"from {len(keys)} shards", flush=True)
    writer.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture")
    ap.add_argument("--checkpoint")
    ap.add_argument("--float", action="store_true", help="keep every tensor float32 (fixtures only)")
    ap.add_argument("--sparse", action="store_true", help="leave all-zero blocks as holes in the output")
    ap.add_argument("out")
    args = ap.parse_args()
    if args.fixture:
        convert_fixture(args.fixture, args.out, args.float)
    elif args.checkpoint:
        convert_checkpoint(args.checkpoint, args.out, args.sparse)
    else:
        ap.error("give --fixture or --checkpoint")


if __name__ == "__main__":
    main()
