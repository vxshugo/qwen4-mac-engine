"""Pack the Qwen4 vocabulary into the engine's tokenizer file.

  make_tokenizer.py <dir with tiktoken.model and tokenizer_config.json> out.q4t

Layout, little-endian:
  "Q4T1", u32 base token count, u32 special token count
  base tokens in id order:   u16 length, bytes
  special tokens:            u32 id, u16 length, bytes (UTF-8 name)

A base token's id is its merge rank. Special ids follow the base tokens; slots
without a name in tokenizer_config.json get the name <|reserved_token_ID|>, as
in the reference tokenizer.
"""

import base64
import json
import pathlib
import struct
import sys

RESERVED_SLOTS = 276  # Qwen4Tokenizer.num_reserved_special_tokens

src, out = pathlib.Path(sys.argv[1]), sys.argv[2]
tokens = []
for line in (src / "tiktoken.model").read_bytes().splitlines():
    if not line.strip():
        continue
    b64, rank = line.split()
    if int(rank) != len(tokens):
        raise ValueError(f"ranks are not contiguous at {rank!r}")
    tokens.append(base64.b64decode(b64))

named = {int(k): v["content"] for k, v in json.loads((src / "tokenizer_config.json").read_text())["added_tokens_decoder"].items()}
first = len(tokens)
specials = [(i, named.get(i, f"<|reserved_token_{i}|>").encode()) for i in range(first, first + RESERVED_SLOTS)]

with open(out, "wb") as f:
    f.write(struct.pack("<4sII", b"Q4T1", len(tokens), len(specials)))
    for t in tokens:
        f.write(struct.pack("<H", len(t)) + t)
    for i, name in specials:
        f.write(struct.pack("<IH", i, len(name)) + name)
print(f"{len(tokens)} base tokens, {len(specials)} special, longest {max(map(len, tokens))} bytes -> {out}")
