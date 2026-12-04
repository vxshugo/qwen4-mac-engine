"""Compares the C tokenizer with tiktoken, built the way the reference
Qwen4Tokenizer builds it, over a corpus meant to hit every branch of the
split pattern and every Unicode character class.

  test_tok.py <dir with tiktoken.model and tokenizer_config.json> <vocab.q4t> <tok_test binary> <work_dir>
"""

import itertools
import json
import pathlib
import struct
import subprocess
import sys
import unicodedata

import tiktoken
from tiktoken.load import load_tiktoken_bpe

src, vocab, binary, work = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], pathlib.Path(sys.argv[4])
work.mkdir(parents=True, exist_ok=True)

PAT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
ranks = load_tiktoken_bpe(str(src / "tiktoken.model"))
named = {int(k): v["content"] for k, v in json.loads((src / "tokenizer_config.json").read_text())["added_tokens_decoder"].items()}
specials = {named.get(i, f"<|reserved_token_{i}|>"): i for i in range(len(ranks), len(ranks) + 276)}
enc = tiktoken.Encoding(name="qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=specials)

cases = []  # (text, allow_special)

prose = [
    "Write a Python function to merge two sorted linked lists. <think>",
    "Reasoning effort is set to high.",
    "Привет, мир! Как дела? Это тест токенизатора: ёжик, съезд, 3.14 и 1 000 000 ₸.",
    "Қазақстан Республикасының салық кодексі — 2026 жылғы өзгерістер.",
    "你好，世界！这是一个测试。日本語のテキストもあります。한국어도 있습니다.",
    "مرحبا بالعالم. هذا اختبار. עברית גם כן. हिन्दी में पाठ।",
    "naïve café déjà vu — Zürich, Ångström, ǆ, ß, İstanbul, ſtraße",
    "e\u0301 a\u0308\u0304 \u0301x \u0301 1\u0301 !\u0301 क्षि नमस्ते",
    "I'm he's they're we've I'll she'd don't 'S 'T 'RE 'Ve 'M 'LL 'D 'ſ 'x ' 's' ''s",
    "emoji 😀👍🏽👨‍👩‍👧‍👦 🇰🇿 text ♥️ ✈ ½ ² ³ Ⅷ ٣ ๓ 〇",
    "def f(x):\n    return x**2 + 1  # comment\n\n\nclass A:\n\tpass\r\n\r\nend",
    'const s = `${a}-${b}`; if (a !== b && c >= 0x1F) { return [1,2,3]; } // ok\n',
    "SELECT * FROM t WHERE id IN (1, 2, 3) AND name LIKE '%abc%';\n",
    "https://example.com/path?q=1&r=2#frag user@example.com 192.168.0.1 2026-12-04T19:41:00Z",
    "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! ...... ------ ====== ******",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "0123456789012345678901234567890123456789",
    "   leading and trailing   ", "\n", " ", "  ", "\t\t\n", " \n ", "a \n b", "a  b", "a   b", "", "a\u00a0b\u2003c\u3000d\u2028e\u0085f",
    "\x00\x01\x7f control \x1b[0m",
]
cases += [(p, False) for p in prose]
cases += [(" ".join(prose), False), ("\n".join(prose), False)]

special_text = [
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>",
    "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
    "text<|endoftext|>more <tool_call>{}</tool_call> <think></think> <|reserved_token_248100|> <|not_special|> <tts_text_bos_single><tts_text_bos>",
    "<<|im_end|>> <|im_end <|im_end|",
]
cases += [(s, True) for s in special_text] + [(s, False) for s in special_text]

atoms = [" ", "\n", "\t", "\r\n", "a", "Я", "1", "!", "'s", "é", "\u0301", "中"]
for combo in itertools.product(atoms, repeat=4):
    cases.append(("".join(combo), False))

# every assigned BMP character, and a sample of the rest, in several contexts
for cp in itertools.chain(range(1, 0x10000), range(0x10000, 0x110000, 7)):
    if 0xD800 <= cp <= 0xDFFF:
        continue
    ch = chr(cp)
    if cp > 0xFFFF and unicodedata.category(ch) == "Cn":
        continue
    cases.append((f"a{ch}b {ch}1{ch}{ch} {ch}\n{ch}'{ch}", False))

with open(work / "corpus.bin", "wb") as f:
    for text, special in cases:
        raw = text.encode("utf-8")
        f.write(struct.pack("<IB", len(raw), int(special)) + raw)

got = subprocess.run([binary, vocab, work / "corpus.bin"], check=True, capture_output=True, text=True).stdout.split("\n")
bad = []
for i, (text, special) in enumerate(cases):
    want = enc.encode(text, allowed_special="all") if special else enc.encode(text, disallowed_special=())
    have = [int(x) for x in got[i].split()]
    if want != have:
        bad.append((text, want, have))

# the worked example from the model's README-tokenizer.md
readme = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198]
have = enc.encode(special_text[1], allowed_special="all")
print("README example ids:", "match" if have == readme and [int(x) for x in got[len(prose) + 2 + 1].split()] == readme else "MISMATCH")

print(f"{len(cases)} cases, {len(bad)} differ from tiktoken")
by_char = {}
for text, want, have in bad[:2000]:
    key = "U+%04X %s" % (ord(text[1]), unicodedata.category(text[1])) if text.startswith("a") and len(text) > 8 else repr(text[:30])
    by_char.setdefault(key, (want, have))
for key, (want, have) in list(by_char.items())[:12]:
    print("  ", key, "\n     want", want[:14], "\n     have", have[:14])
print("PASS" if not bad else "FAIL")
sys.exit(bool(bad))
