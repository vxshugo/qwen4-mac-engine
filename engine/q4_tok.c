/*
 * Tokenizer: the tiktoken byte-pair encoding Qwen4 uses.
 *
 * Text is first cut into pieces by the pattern
 *
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)
 *   | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
 *   | \p{N}
 *   |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
 *   | \s*[\r\n]+
 *   | \s+(?!\S)
 *   | \s+
 *
 * (alternatives tried in order), written out by hand in next_piece(). Each
 * piece is then merged from single bytes upward, always joining the adjacent
 * pair whose result has the lowest rank, until no pair is in the vocabulary.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "q4.h"
#include "q4_unicode.h"

struct Q4Tok {
    uint8_t *blob;
    int n_base, n_special;
    const uint8_t **bytes; /* [n_base + n_special] */
    uint16_t *len;
    int *special_id;       /* [n_special] */
    uint32_t *slot;        /* hash of base tokens: id + 1, or 0 */
    uint32_t mask;
};

/* --------------------------------------------------------------- loading */

static uint32_t hash_bytes(const uint8_t *p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u;
    return h;
}

static int lookup(const Q4Tok *t, const uint8_t *p, size_t n) {
    for (uint32_t i = hash_bytes(p, n) & t->mask;; i = (i + 1) & t->mask) {
        uint32_t s = t->slot[i];
        if (!s) return -1;
        if (t->len[s - 1] == n && !memcmp(t->bytes[s - 1], p, n)) return (int)s - 1;
    }
}

Q4Tok *q4_tok_open(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) q4_die("cannot open", path);
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    Q4Tok *t = calloc(1, sizeof *t);
    t->blob = malloc(size > 0 ? (size_t)size : 1);
    if (size < 12 || fread(t->blob, 1, (size_t)size, f) != (size_t)size) q4_die("cannot read", path);
    fclose(f);
    if (memcmp(t->blob, "Q4T1", 4)) q4_die("not a .q4t file", path);
    uint32_t nb, ns;
    memcpy(&nb, t->blob + 4, 4);
    memcpy(&ns, t->blob + 8, 4);
    t->n_base = (int)nb;
    t->n_special = (int)ns;
    int total = t->n_base + t->n_special;
    t->bytes = calloc(total, sizeof *t->bytes);
    t->len = calloc(total, sizeof *t->len);
    t->special_id = calloc(t->n_special + 1, sizeof *t->special_id);
    t->mask = 1;
    while (t->mask < 2 * nb) t->mask <<= 1;
    t->slot = calloc(t->mask, sizeof *t->slot);
    t->mask--;

    const uint8_t *p = t->blob + 12, *end = t->blob + size;
    for (int i = 0; i < total; i++) {
        if (i >= t->n_base) {
            if (p + 4 > end) q4_die("truncated", path);
            uint32_t id;
            memcpy(&id, p, 4);
            p += 4;
            t->special_id[i - t->n_base] = (int)id;
        }
        if (p + 2 > end) q4_die("truncated", path);
        uint16_t n;
        memcpy(&n, p, 2);
        p += 2;
        if (p + n > end) q4_die("truncated", path);
        t->bytes[i] = p;
        t->len[i] = n;
        p += n;
        if (i < t->n_base) {
            uint32_t s = hash_bytes(t->bytes[i], n) & t->mask;
            while (t->slot[s]) s = (s + 1) & t->mask;
            t->slot[s] = (uint32_t)i + 1;
        }
    }
    return t;
}

int q4_tok_count(const Q4Tok *t) { return t->n_base + t->n_special; }

const char *q4_tok_bytes(const Q4Tok *t, int id, size_t *len) {
    int i = -1;
    if (id >= 0 && id < t->n_base) i = id;
    else
        for (int s = 0; s < t->n_special; s++)
            if (t->special_id[s] == id) i = t->n_base + s;
    if (i < 0) return NULL;
    *len = t->len[i];
    return (const char *)t->bytes[i];
}

int q4_tok_special(const Q4Tok *t, const char *name) {
    size_t n = strlen(name);
    for (int s = 0; s < t->n_special; s++)
        if (t->len[t->n_base + s] == n && !memcmp(t->bytes[t->n_base + s], name, n)) return t->special_id[s];
    return -1;
}

/* ------------------------------------------------------------ characters */

/* Decodes one code point; malformed bytes come back one at a time as U+FFFD. */
static size_t decode(const uint8_t *s, size_t n, uint32_t *cp) {
    uint8_t b = s[0];
    if (b < 0x80) { *cp = b; return 1; }
    size_t need = b >= 0xF0 ? 3 : b >= 0xE0 ? 2 : b >= 0xC0 ? 1 : 0;
    if (!need || need >= n) { *cp = 0xFFFD; return 1; }
    uint32_t v = b & (0x3F >> need);
    for (size_t i = 1; i <= need; i++) {
        if ((s[i] & 0xC0) != 0x80) { *cp = 0xFFFD; return 1; }
        v = v << 6 | (s[i] & 0x3F);
    }
    *cp = v;
    return need + 1;
}

static int in_ranges(const Q4Range *r, size_t count, uint32_t cp) {
    size_t lo = 0, hi = count;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp > r[mid].hi) lo = mid + 1;
        else if (cp < r[mid].lo) hi = mid;
        else return 1;
    }
    return 0;
}

#define COUNT(a) (sizeof(a) / sizeof *(a))
static int is_L(uint32_t c) {
    if (c < 0x80) return (c | 0x20) >= 'a' && (c | 0x20) <= 'z';
    return in_ranges(q4_cat_L, COUNT(q4_cat_L), c);
}
static int is_M(uint32_t c) { return c >= 0x300 && in_ranges(q4_cat_M, COUNT(q4_cat_M), c); }
static int is_N(uint32_t c) {
    if (c < 0x80) return c >= '0' && c <= '9';
    return in_ranges(q4_cat_N, COUNT(q4_cat_N), c);
}
/* The Unicode White_Space property, which is what \s means here. */
static int is_space(uint32_t c) {
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680
        || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
/* Case folding for the contraction suffixes: ASCII, plus the long s that folds to s. */
static uint32_t fold(uint32_t c) {
    if (c >= 'A' && c <= 'Z') return c + 32;
    return c == 0x17F ? 's' : c;
}

/* Length in bytes of the leading run of letters and marks. */
static size_t run_LM(const uint8_t *s, size_t n) {
    size_t i = 0;
    while (i < n) {
        uint32_t c;
        size_t l = decode(s + i, n - i, &c);
        if (!is_L(c) && !is_M(c)) break;
        i += l;
    }
    return i;
}

/* Length of the next piece of the split pattern; n > 0. */
static size_t next_piece(const uint8_t *s, size_t n) {
    uint32_t c0, c1 = 0, c2 = 0;
    size_t l0 = decode(s, n, &c0), l1 = 0, l2 = 0;

    /* (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (c0 == '\'' && n > 1) {
        l1 = decode(s + 1, n - 1, &c1);
        c1 = fold(c1);
        if (n > 1 + l1) { l2 = decode(s + 1 + l1, n - 1 - l1, &c2); c2 = fold(c2); }
        if (c1 == 's' || c1 == 't') return 1 + l1;
        if (l2 && c2 == 'e' && (c1 == 'r' || c1 == 'v')) return 1 + l1 + l2;
        if (c1 == 'm') return 1 + l1;
        if (l2 && c1 == 'l' && c2 == 'l') return 1 + l1 + l2;
        if (c1 == 'd') return 1 + l1;
    }

    /* [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
    if (c0 != '\r' && c0 != '\n' && !is_L(c0) && !is_N(c0)) {
        size_t k = run_LM(s + l0, n - l0);
        if (k) return l0 + k;
    }
    size_t k = run_LM(s, n);
    if (k) return k;

    /* \p{N} */
    if (is_N(c0)) return l0;

    /*  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* */
    size_t i = c0 == ' ' ? 1 : 0, start = i;
    while (i < n) {
        uint32_t c;
        size_t l = decode(s + i, n - i, &c);
        if (is_space(c) || is_L(c) || is_M(c) || is_N(c)) break;
        i += l;
    }
    if (i > start) {
        while (i < n && (s[i] == '\r' || s[i] == '\n')) i++;
        return i;
    }

    /* \s*[\r\n]+  |  \s+(?!\S)  |  \s+ */
    size_t run = 0, after_newline = 0, last_start = 0, chars = 0;
    while (run < n) {
        uint32_t c;
        size_t l = decode(s + run, n - run, &c);
        if (!is_space(c)) break;
        last_start = run;
        run += l;
        chars++;
        if (c == '\r' || c == '\n') after_newline = run;
    }
    if (after_newline) return after_newline;      /* up to the last line break of the run */
    if (run == n || chars == 1) return run ? run : l0;
    return last_start;                            /* leave one space for the next piece */
}

/* ------------------------------------------------------------------- BPE */

typedef struct { size_t n, max; int *out; } Sink;
static void emit(Sink *k, int id) {
    if (k->n < k->max) k->out[k->n] = id;
    k->n++;
}

static void encode_piece(const Q4Tok *t, const uint8_t *p, size_t n, Sink *k) {
    int whole = lookup(t, p, n);
    if (whole >= 0) { emit(k, whole); return; }

    /* part i covers bytes [start[i], start[i + 1]); rank[i] is the rank of parts i and i + 1 joined */
    size_t parts = n;
    size_t *start = malloc(sizeof(size_t) * (n + 1));
    int *rank = malloc(sizeof(int) * n);
    for (size_t i = 0; i <= n; i++) start[i] = i;
    for (size_t i = 0; i + 1 < n; i++) rank[i] = lookup(t, p + i, 2);
    for (;;) {
        size_t best = parts;
        for (size_t i = 0; i + 1 < parts; i++)
            if (rank[i] >= 0 && (best == parts || rank[i] < rank[best])) best = i;
        if (best == parts) break;
        memmove(start + best + 1, start + best + 2, sizeof(size_t) * (parts - best - 1));
        memmove(rank + best, rank + best + 1, sizeof(int) * (parts - best - 1));
        parts--;
        if (best + 1 < parts) rank[best] = lookup(t, p + start[best], start[best + 2] - start[best]);
        if (best > 0) rank[best - 1] = lookup(t, p + start[best - 1], start[best + 1] - start[best - 1]);
    }
    for (size_t i = 0; i < parts; i++) {
        int id = lookup(t, p + start[i], start[i + 1] - start[i]);
        if (id < 0) q4_die("vocabulary lacks a single-byte token", NULL);
        emit(k, id);
    }
    free(start);
    free(rank);
}

static void encode_ordinary(const Q4Tok *t, const uint8_t *s, size_t n, Sink *k) {
    for (size_t i = 0; i < n;) {
        size_t l = next_piece(s + i, n - i);
        encode_piece(t, s + i, l, k);
        i += l;
    }
}

size_t q4_tok_encode(const Q4Tok *t, const char *text, size_t len, int allow_special, int *out, size_t max) {
    const uint8_t *s = (const uint8_t *)text;
    Sink k = { 0, max, out };
    size_t from = 0;
    for (size_t i = 0; allow_special && i < len; i++) {
        if (s[i] != '<') continue;
        for (int sp = 0; sp < t->n_special; sp++) {
            size_t n = t->len[t->n_base + sp];
            if (n <= len - i && !memcmp(s + i, t->bytes[t->n_base + sp], n)) {
                encode_ordinary(t, s + from, i - from, &k);
                emit(&k, t->special_id[sp]);
                from = i + n;
                i = from - 1;
                break;
            }
        }
    }
    encode_ordinary(t, s + from, len - from, &k);
    return k.n;
}
