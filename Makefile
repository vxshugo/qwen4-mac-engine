# Qwen4-MoE engine: builds and parity checks.
#
#   make             the generator, build/q4
#   make check       native build: C reference and engine against the PyTorch fixtures
#   make check-wide  the same against a model with the real per-layer sizes (generates 1.8 GB in build/)
#   make check-san   the same under the address, undefined-behaviour and thread sanitizers
#   make check-tok   tokenizer against tiktoken (needs .venv and the model's tokenizer files in TOKDIR)
#   make check-a64   ARM64 build with the assembly kernels, run under emulation
#   make macos       cross-build the macOS arm64 binaries (they cannot run here)
#   make check-convert  the real-checkpoint conversion path, on a miniature checkpoint (needs .venv)
#   make fixtures    regenerate the fixtures from the PyTorch reference (needs .venv)
#
# On a Mac, `make check` builds natively with the assembly kernels.

CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -pthread
PY ?= .venv/bin/python
ZIG ?= $(PY) -m ziglang
QEMU_A64 ?= ../llm-asm-bench/tools/qemu-user/usr/bin/qemu-aarch64

ENGINE := engine/q4_model.c engine/q4_weights.c engine/q4_kernels.c engine/q4_pool.c
TOK := engine/q4_tok.c
# Directory holding the model's tiktoken.model and tokenizer_config.json.
TOKDIR ?= ../llm-asm-bench/qwen4-ref/tok
ASM := engine/q4_dot_a64.S
HEADERS := engine/q4.h engine/q4_unicode.h
FIX := tests/fixtures/tiny
FIXQ := tests/fixtures/tiny-q8
WIDE_TOL ?= 2e-4

# The assembly is for arm64 only; elsewhere the portable kernels are used.
ifeq ($(shell uname -m),arm64)
NATIVE_ASM := $(ASM)
else ifeq ($(shell uname -m),aarch64)
NATIVE_ASM := $(ASM)
endif

all: build/q4

build/q4: engine/q4_main.c $(ENGINE) $(TOK) $(NATIVE_ASM) $(HEADERS)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ engine/q4_main.c $(ENGINE) $(TOK) $(NATIVE_ASM) -lm

build/tok_test: tests/tok_test.c $(TOK) engine/q4_weights.c $(HEADERS)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ tests/tok_test.c $(TOK) engine/q4_weights.c

# The vocabulary in the engine's format, from the model's own tokenizer files.
build/qwen4.q4t: tools/make_tokenizer.py $(TOKDIR)/tiktoken.model
	@mkdir -p build
	$(PY) tools/make_tokenizer.py $(TOKDIR) $@

build/q4ref: ref/q4ref.c
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ $< -lm

build/q4check: engine/q4_check.c $(ENGINE) $(NATIVE_ASM) $(HEADERS)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ engine/q4_check.c $(ENGINE) $(NATIVE_ASM) -lm

build/kernel_test: tests/kernel_test.c engine/q4_kernels.c $(NATIVE_ASM) $(HEADERS)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ tests/kernel_test.c engine/q4_kernels.c $(NATIVE_ASM)

# Weight files for the fixtures: float32 as is, and int8.
build/tiny-f32.q4w: tools/convert.py $(FIX)/weights.bin
	@mkdir -p build
	$(PY) tools/convert.py --fixture $(FIX) $@ --float

build/tiny-q8.q4w: tools/convert.py $(FIXQ)/weights.bin
	@mkdir -p build
	$(PY) tools/convert.py --fixture $(FIXQ) $@

# tiny:    random float weights; the float engine must match to rounding.
# tiny-q8: the same model with weights rounded to what int8 can hold, so the
#          int8 engine differs from it only by its 15-bit activation rounding.
fixtures:
	$(PY) tools/make_tiny.py $(FIX) 45
	$(PY) tools/make_tiny.py $(FIXQ) 45 snap

check: build/q4ref build/q4check build/kernel_test build/q4 build/tiny-f32.q4w build/tiny-q8.q4w
	./build/q4ref $(FIX)
	./build/kernel_test
	./build/q4check build/tiny-f32.q4w $(FIX)
	./build/q4check build/tiny-q8.q4w $(FIXQ) 0.02 0.02 1
	sh tests/greedy.sh ./build/q4 build/tiny-f32.q4w $(FIX)
	sh tests/greedy.sh ./build/q4 build/tiny-q8.q4w $(FIXQ)
	sh tests/threads.sh ./build/q4check build/tiny-q8.q4w $(FIXQ)

# A model with the real per-layer sizes (see tools/make_tiny.py), generated
# into build/ on first use. Its weights are int8-representable, so one fixture
# serves both the float and the int8 path.
WIDE := build/wide
$(WIDE)/weights.bin: tools/make_tiny.py
	$(PY) tools/make_tiny.py $(WIDE) 45 snap wide

build/wide-f32.q4w: tools/convert.py $(WIDE)/weights.bin
	$(PY) tools/convert.py --fixture $(WIDE) $@ --float

build/wide-q8.q4w: tools/convert.py $(WIDE)/weights.bin
	$(PY) tools/convert.py --fixture $(WIDE) $@

check-wide: build/q4ref build/q4check build/q4 build/wide-f32.q4w build/wide-q8.q4w
	./build/q4ref $(WIDE) $(WIDE_TOL)
	Q4_THREADS=0 ./build/q4check build/wide-f32.q4w $(WIDE) $(WIDE_TOL) $(WIDE_TOL) 1
	Q4_THREADS=0 ./build/q4check build/wide-q8.q4w $(WIDE) 0.02 0.02 1
	sh tests/greedy.sh "./build/q4 --threads 0" build/wide-q8.q4w $(WIDE)
	sh tests/threads.sh ./build/q4check build/wide-q8.q4w $(WIDE)

check-wide-a64: build/q4check-a64 build/q4-a64 build/wide-q8.q4w
	Q4_THREADS=0 $(QEMU_A64) -cpu max build/q4check-a64 build/wide-q8.q4w $(WIDE) 0.02 0.02 1
	sh tests/threads.sh "$(QEMU_A64) -cpu max build/q4check-a64" build/wide-q8.q4w $(WIDE)

# The same checks with the address and undefined-behaviour sanitizers. Leak
# reports are off: the programs keep their allocations until they exit.
check-san: export ASAN_OPTIONS = detect_leaks=0
SAN := $(CC) -O1 -g -Wall -Wextra -pthread -fsanitize=address,undefined -fno-sanitize-recover=all
check-san: build/tiny-f32.q4w build/tiny-q8.q4w build/qwen4.q4t
	@mkdir -p build/san
	$(SAN) -o build/san/q4check engine/q4_check.c $(ENGINE) $(NATIVE_ASM) -lm
	$(SAN) -o build/san/q4 engine/q4_main.c $(ENGINE) $(TOK) $(NATIVE_ASM) -lm
	$(SAN) -o build/san/kernel_test tests/kernel_test.c engine/q4_kernels.c $(NATIVE_ASM)
	$(SAN) -o build/san/tok_test tests/tok_test.c $(TOK) engine/q4_weights.c
	./build/san/kernel_test
	./build/san/q4check build/tiny-f32.q4w $(FIX)
	./build/san/q4check build/tiny-q8.q4w $(FIXQ) 0.02 0.02 1
	sh tests/greedy.sh ./build/san/q4 build/tiny-q8.q4w $(FIXQ)
	sh tests/threads.sh ./build/san/q4check build/tiny-q8.q4w $(FIXQ)
	$(PY) tests/test_tok.py $(TOKDIR) build/qwen4.q4t build/san/tok_test build/toktest
	sh tests/prompt.sh ./build/san/q4 build/qwen4.q4t
	$(CC) -O1 -g -pthread -fsanitize=thread -o build/san/q4check-tsan engine/q4_check.c $(ENGINE) $(NATIVE_ASM) -lm
	Q4_THREADS=4 Q4_PAR_MIN=1 ./build/san/q4check-tsan build/tiny-q8.q4w $(FIXQ) 0.02 0.02 1

# Tokenizer: every case against tiktoken, then the chat prompt against the
# worked example in the model's README-tokenizer.md.
check-tok: build/tok_test build/q4 build/qwen4.q4t
	$(PY) tests/test_tok.py $(TOKDIR) build/qwen4.q4t build/tok_test build/toktest
	sh tests/prompt.sh ./build/q4 build/qwen4.q4t

check-convert:
	$(PY) tests/test_convert.py $(FIX) build/convtest

# ---- cross builds from an x86 Linux host; zig comes from the .venv (ziglang)

A64 := $(ZIG) cc $(CFLAGS) -target aarch64-linux-musl -static

build/q4check-a64: engine/q4_check.c $(ENGINE) $(ASM) $(HEADERS)
	@mkdir -p build
	$(A64) -o $@ engine/q4_check.c $(ENGINE) $(ASM) -lm

build/kernel_test-a64: tests/kernel_test.c engine/q4_kernels.c $(ASM) $(HEADERS)
	@mkdir -p build
	$(A64) -o $@ tests/kernel_test.c engine/q4_kernels.c $(ASM)

build/q4-a64: engine/q4_main.c $(ENGINE) $(TOK) $(ASM) $(HEADERS)
	@mkdir -p build
	$(A64) -o $@ engine/q4_main.c $(ENGINE) $(TOK) $(ASM) -lm

check-a64: build/q4check-a64 build/kernel_test-a64 build/q4-a64 build/tiny-f32.q4w build/tiny-q8.q4w
	$(QEMU_A64) -cpu max build/kernel_test-a64
	$(QEMU_A64) -cpu max build/q4check-a64 build/tiny-f32.q4w $(FIX)
	$(QEMU_A64) -cpu max build/q4check-a64 build/tiny-q8.q4w $(FIXQ) 0.02 0.02 1
	sh tests/greedy.sh "$(QEMU_A64) -cpu max build/q4-a64" build/tiny-q8.q4w $(FIXQ)
	sh tests/threads.sh "$(QEMU_A64) -cpu max build/q4check-a64" build/tiny-q8.q4w $(FIXQ)

# Only proves that the macOS arm64 binaries build and link.
macos: engine/q4_main.c engine/q4_check.c tests/kernel_test.c $(ENGINE) $(TOK) $(ASM) $(HEADERS)
	@mkdir -p build
	$(ZIG) cc $(CFLAGS) -target aarch64-macos -o build/q4-macos engine/q4_main.c $(ENGINE) $(TOK) $(ASM)
	$(ZIG) cc $(CFLAGS) -target aarch64-macos -o build/q4check-macos engine/q4_check.c $(ENGINE) $(ASM)
	$(ZIG) cc $(CFLAGS) -target aarch64-macos -o build/kernel_test-macos tests/kernel_test.c engine/q4_kernels.c $(ASM)

.PHONY: all fixtures check check-wide check-wide-a64 check-san check-tok check-convert check-a64 macos
