"""Hashing constants of the n-gram embedding, derived as the reference model
derives them (Qwen4MoeTextNGramEmbedding), without needing PyTorch."""

import math

MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15


def _splitmix64(value):
    value = (value + GAMMA) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def _is_prime(value):
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % d for d in range(3, math.isqrt(value) + 1, 2))


def _next_prime(value):
    value += 1
    while not _is_prime(value):
        value += 1
    return value


def ngram_constants(text_config, seed=1234, ple_layer_index=0):
    """Returns the three config lines the engine needs, as a dict of strings,
    plus the padded row count of the table under the key `ngram_rows`."""
    t = text_config
    heads = (t["ngram_size"] - 1) * t["heads_per_ngram"]
    sizes, offsets, total = [], [], 0
    prime = t["ngram_vocab_size_base"] - 1
    for _ in range(ple_layer_index * heads):
        prime = _next_prime(prime)
    for _ in range(heads):
        prime = _next_prime(prime)
        sizes.append(prime)
        offsets.append(total)
        total += prime
    divisor = t["make_ngram_vocab_size_divisible_by"]
    padded = math.ceil(total / divisor) * divisor

    multiplier_max = ((1 << 63) - 1) // max(t["vocab_size"], 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + 10007 * ple_layer_index
    multipliers = [
        2 * (_splitmix64((base_seed + GAMMA * (i + 1)) & MASK64) % half_bound) + 1 for i in range(t["ngram_size"])
    ]
    return {
        "ngram_head_sizes": ",".join(map(str, sizes)),
        "ngram_head_offsets": ",".join(map(str, offsets)),
        "ngram_multipliers": ",".join(map(str, multipliers)),
        "ngram_rows": padded,
    }
