"""Make a zero-filled stand-in for the real checkpoint, for layout tests.

  sparse_checkpoint.py <dir with config.json and index.json> <out_dir> [repo]

Downloads only the safetensors header of every shard (names, shapes, offsets;
a few hundred kilobytes each) and creates files of the full size whose data is
a hole, so they take no disk space. Every float tensor reads as zeros; the few
integer buffers (n-gram hashing constants, some hundred bytes) are downloaded
for real. The converter
and the engine can then be run against the real names and the real sizes
without the 114 GB of weights.
"""

import json
import pathlib
import shutil
import struct
import sys
import urllib.request

src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
repo = sys.argv[3] if len(sys.argv) > 3 else "Qwen/Qwen4-35B-A3B"
out.mkdir(parents=True, exist_ok=True)


def fetch(name, first, last):
    req = urllib.request.Request(
        f"https://huggingface.co/{repo}/resolve/main/{name}", headers={"Range": f"bytes={first}-{last}"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


index = src / "index.json" if (src / "index.json").exists() else src / "model.safetensors.index.json"
shutil.copy(index, out / "model.safetensors.index.json")
shutil.copy(src / "config.json", out / "config.json")
shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
total = tensors = 0
for name in shards:
    target = out / name
    if not target.exists():
        (size,) = struct.unpack("<Q", fetch(name, 0, 7))
        header = fetch(name, 8, 8 + size - 1)
        entries = {k: v for k, v in json.loads(header).items() if k != "__metadata__"}
        end = max(v["data_offsets"][1] for v in entries.values())
        with open(target, "wb") as f:
            f.write(struct.pack("<Q", size) + header)
            f.truncate(8 + size + end)
            for v in entries.values():
                if v["dtype"].startswith(("I", "U")):
                    a, b = v["data_offsets"]
                    f.seek(8 + size + a)
                    f.write(fetch(name, 8 + size + a, 8 + size + b - 1))
    with open(target, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        tensors += len([k for k in json.loads(f.read(size)) if k != "__metadata__"])
    total += target.stat().st_size
print(f"{len(shards)} shards, {tensors} tensors, {total / 1e9:.1f} GB apparent size -> {out}")
