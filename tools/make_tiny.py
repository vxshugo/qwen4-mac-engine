"""Build a tiny random Qwen4-MoE text model and dump parity fixtures.

  make_tiny.py [out_dir] [tokens] [snap|-] [wide]

"wide" takes every per-layer size from the real model's config (ref/config.json:
hidden 2048, the real head counts and sizes, expert width, stream count) and
shrinks only what multiplies the size without adding code paths: 4 layers,
16 experts, a 4096-token vocabulary, a small n-gram table. About 1.8 GB.

Writes into the output directory (tests/fixtures/tiny by default):
  weights.bin + weights.idx  flat float32 tensors (name, shape, offset)
  config.txt                 key=value model constants for the C reference
  tokens.txt                 the token ids fed to the model
  logits_full.f32            logits of one uncached forward, [T, V]
  logits_step.f32            logits of token-by-token cached decode, [T, V]
  greedy.txt                 greedy continuation of the first ten tokens, one id per line
  layers_full.f32            output of every decoder layer, [L, T, hc*H]
  final_full.f32             hidden state after the final stream mixer, [T, H]
"""

import pathlib
import sys

import numpy as np
import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/tiny")
T = int(sys.argv[2]) if len(sys.argv) > 2 else 45
# "snap": round every matrix to the values int8 storage can hold, so that the
# reference computes exactly what an int8 engine with exact activations would.
SNAP = len(sys.argv) > 3 and sys.argv[3] == "snap"
EOS = 3

WIDE = len(sys.argv) > 4 and sys.argv[4] == "wide"

if WIDE:
    import json

    real = json.loads((pathlib.Path(__file__).resolve().parent.parent / "ref" / "config.json").read_text())
    real = dict(real.get("text_config", real))
    for key in ("model_type", "dtype", "mtp", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings"):
        real.pop(key, None)
    real.update(
        vocab_size=4096,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_experts=16,
        ngram_vocab_size_base=20000,
        split_ngram_parts=1,
        indexer_budget=8,
        bos_token_id=EOS,
        eos_token_id=EOS,
    )
    cfg = Qwen4MoeTextConfig(**real)
else:
    cfg = Qwen4MoeTextConfig(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4096,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        layer_types=["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"],
        bos_token_id=EOS,
        eos_token_id=EOS,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=128,
        split_ngram_parts=1,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        tie_word_embeddings=False,
)

torch.manual_seed(0)
model = Qwen4MoeForCausalLM(cfg).eval().float()

# Default init leaves norms, routers and gates at zero or one; randomise every
# tensor so that a wrong formula cannot hide behind a neutral weight.
gen = torch.Generator().manual_seed(1)
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith("A_log"):
            p.copy_(torch.log(torch.empty_like(p).uniform_(0.05, 4.0, generator=gen)))
        elif p.ndim == 1:
            p.copy_(torch.randn(p.shape, generator=gen) * 0.2)
        elif "ngram_embedding" in name or "embed_tokens" in name:
            p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
        else:
            fan_in = p[0].numel() if p.ndim > 1 else p.numel()
            p.copy_(torch.randn(p.shape, generator=gen) * (1.5 / fan_in**0.5))

if SNAP:
    from convert import is_matrix, quantise_rows

    with torch.no_grad():
        for name, p in model.named_parameters():
            if is_matrix(name, p.shape):
                q, scale = quantise_rows(p.numpy().reshape(-1, p.shape[-1]))
                p.copy_(torch.from_numpy((q.astype(np.float32) * scale[:, None]).reshape(p.shape)))

rng = np.random.default_rng(2)
tokens = rng.integers(4, cfg.vocab_size, size=T)
tokens[0] = EOS  # sequences start after an end-of-text marker
tokens[17] = EOS  # and one in the middle resets the n-gram context
ids = torch.tensor(tokens[None, :], dtype=torch.long)

with torch.no_grad():
    # Hooks give the exact output of every decoder layer; `output_hidden_states`
    # reports layer inputs and swaps the last entry for the mixed final state.
    captured = []
    hooks = [
        layer.register_forward_hook(lambda _m, _i, out: captured.append(out[0].clone()))
        for layer in model.model.layers
    ]
    full = model(input_ids=ids, use_cache=False, output_hidden_states=True)
    for hook in hooks:
        hook.remove()
    logits_full = full.logits[0].numpy()
    layers_full = torch.stack(captured).numpy()
    final_full = full.hidden_states[-1][0].numpy()
    assert final_full.shape[-1] == cfg.hidden_size and layers_full.shape[-1] == cfg.hc_count * cfg.hidden_size

    cache = None
    steps = []
    for t in range(T):
        out = model(input_ids=ids[:, t : t + 1], cache=cache, use_cache=True)
        cache = out.cache
        steps.append(out.logits[0, 0].numpy())
    logits_step = np.stack(steps)

    # greedy continuation of the first ten tokens, for the generation loop
    cache, greedy = None, []
    out = model(input_ids=ids[:, :10], cache=None, use_cache=True)
    for _ in range(24):
        nxt = int(out.logits[0, -1].argmax())
        if nxt == EOS:
            break
        greedy.append(nxt)
        out = model(input_ids=torch.tensor([[nxt]]), cache=out.cache, use_cache=True)

diff = np.abs(logits_full - logits_step).max()
print(f"T={T} logits range [{logits_full.min():.3f}, {logits_full.max():.3f}]")
print(f"full vs step max abs diff: {diff:.3e}")
print("argmax agree:", int((logits_full.argmax(-1) == logits_step.argmax(-1)).sum()), "/", T)

OUT.mkdir(parents=True, exist_ok=True)
state = {k: v for k, v in model.state_dict().items()}
with open(OUT / "weights.bin", "wb") as fb, open(OUT / "weights.idx", "w") as fi:
    off = 0
    for name, tensor in state.items():
        if tensor.dtype in (torch.int64, torch.int32):
            arr = tensor.numpy().astype(np.int64)
            kind = "i64"
        else:
            arr = tensor.numpy().astype(np.float32)
            kind = "f32"
        fb.write(arr.tobytes())
        shape = "x".join(str(d) for d in arr.shape) or "1"
        fi.write(f"{name} {kind} {shape} {off}\n")
        off += arr.nbytes

t = cfg
rope_dim = int(t.head_dim * t.rope_parameters["partial_rotary_factor"])
with open(OUT / "config.txt", "w") as f:
    for key, value in {
        "vocab_size": t.vocab_size,
        "hidden_size": t.hidden_size,
        "num_layers": t.num_hidden_layers,
        "num_heads": t.num_attention_heads,
        "num_kv_heads": t.num_key_value_heads,
        "head_dim": t.head_dim,
        "rope_dim": rope_dim,
        "rope_theta": t.rope_parameters["rope_theta"],
        "lin_conv_kernel": t.linear_conv_kernel_dim,
        "lin_key_head_dim": t.linear_key_head_dim,
        "lin_value_head_dim": t.linear_value_head_dim,
        "lin_key_heads": t.linear_num_key_heads,
        "lin_value_heads": t.linear_num_value_heads,
        "moe_inter": t.moe_intermediate_size,
        "shared_inter": t.shared_expert_intermediate_size,
        "num_experts": t.num_experts,
        "experts_per_tok": t.num_experts_per_tok,
        "norm_topk_prob": int(t.norm_topk_prob),
        "hc_count": t.hc_count,
        "hc_lowrank": t.hc_lowrank,
        "ple_layer": t.ple_layer_ids[0] - 1,
        "ple_embed_dim": t.ple_embed_dim,
        "ple_conv_kernel": t.ple_conv_kernel_size,
        "ngram_size": t.ngram_size,
        "heads_per_ngram": t.heads_per_ngram,
        "idx_heads": t.indexer_n_heads,
        "idx_head_dim": t.indexer_head_dim,
        "idx_budget": t.indexer_budget,
        "idx_ratio": t.indexer_compress_ratio,
        "eos": EOS,
        "rms_eps": t.rms_norm_eps,
        "layer_types": "".join("L" if x == "linear_attention" else "A" for x in t.layer_types),
    }.items():
        f.write(f"{key}={value}\n")

ple = model.model.layers[t.ple_layer_ids[0] - 1].ple.ple_embedding
with open(OUT / "config.txt", "a") as f:
    f.write("ngram_head_sizes=" + ",".join(str(x) for x in ple.head_vocab_sizes) + "\n")
    f.write("ngram_head_offsets=" + ",".join(str(x) for x in ple.head_offsets) + "\n")
    f.write("ngram_multipliers=" + ",".join(str(int(x)) for x in ple.layer_multipliers) + "\n")

np.savetxt(OUT / "tokens.txt", tokens, fmt="%d")
(OUT / "greedy.txt").write_text("".join(f"{t}\n" for t in greedy))
print("greedy continuation:", len(greedy), "tokens")
logits_full.astype(np.float32).tofile(OUT / "logits_full.f32")
logits_step.astype(np.float32).tofile(OUT / "logits_step.f32")
if layers_full is not None:
    layers_full.astype(np.float32).tofile(OUT / "layers_full.f32")
    final_full.astype(np.float32).tofile(OUT / "final_full.f32")
    print("layers_full", layers_full.shape)
print("wrote", OUT, "tensors:", len(state))
