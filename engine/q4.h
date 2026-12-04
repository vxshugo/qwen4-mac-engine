/* Qwen4-MoE text inference engine: shared declarations. */
#ifndef Q4_H
#define Q4_H

#include <stddef.h>
#include <stdint.h>

/* ------------------------------------------------------------- weights */

enum { Q4_F32 = 0, Q4_I8 = 1 };

typedef struct {
    char name[160];
    uint32_t kind, ndim;
    uint64_t dim[4];
    size_t rows, cols;  /* the tensor viewed as [rows, cols], cols = last dimension */
    const float *f;     /* Q4_F32 */
    const int8_t *q;    /* Q4_I8: value = scale[row] * q */
    const float *scale; /* Q4_I8: [rows] */
} Q4Tensor;

typedef struct {
    int vocab, H, L, nh, nkv, hd, rope_dim;
    double rope_theta;
    int lin_K, lin_dk, lin_dv, lin_nk, lin_nv;
    int moe_inter, shared_inter, n_exp, exp_k, norm_topk;
    int hc, hc_rank;
    int ple_layer, ple_E, ple_K, ngram, hpn;
    int idx_nh, idx_hd, idx_budget, idx_ratio;
    int eos;
    float eps;
    char types[256]; /* one char per layer: 'L' linear attention, 'A' indexed attention */
    int64_t ng_size[64], ng_off[64], ng_mult[8];
} Q4Config;

typedef struct {
    const uint8_t *map;
    size_t size;
    Q4Tensor *t;
    int n;
    Q4Config cfg;
} Q4Weights;

/* Maps a .q4w file read-only. Exits with a message on any error. */
void q4_weights_open(Q4Weights *w, const char *path);
/* Looks a tensor up by name; `fmt` may contain one %d for the layer. Exits if missing. */
const Q4Tensor *q4_tensor(const Q4Weights *w, const char *fmt, int layer);

/* ------------------------------------------------------------- kernels */

/*
 * Two int8 dot products per weight row, sharing one pass over the weights:
 *   hi[r] = sum_c W[r][c] * xhi[c],  lo[r] = sum_c W[r][c] * xlo[c]
 * W: [rows][cols] int8. Sums are exact int32; cols * 127 * 127 must fit.
 */
void q4_dot2_i8(int32_t *hi, int32_t *lo, const int8_t *W, const int8_t *xhi, const int8_t *xlo, size_t rows,
                size_t cols);
/* The portable version of the same, always available for cross-checking. */
void q4_dot2_i8_c(int32_t *hi, int32_t *lo, const int8_t *W, const int8_t *xhi, const int8_t *xlo, size_t rows,
                  size_t cols);
/* Name of the implementation q4_dot2_i8 dispatches to. */
const char *q4_kernel_name(void);

/* ------------------------------------------------------------- threads */

typedef void (*Q4Job)(void *arg, size_t begin, size_t end);

/* Starts the pool; threads <= 0 picks the default. Without this call everything runs on the caller. */
void q4_pool_init(int threads);
int q4_pool_threads(void);
/* Performance cores on a Mac, online processors elsewhere. */
int q4_default_threads(void);
/*
 * Runs fn over [0, count) in pieces of `chunk` items, on the pool and the
 * calling thread, and returns when all are done. Not reentrant: fn must not
 * call q4_parallel.
 */
void q4_parallel(size_t count, size_t chunk, Q4Job fn, void *arg);

/* --------------------------------------------------------------- model */

typedef struct Q4Model Q4Model;

/* max_tokens bounds the context the caches are sized for. */
Q4Model *q4_model_new(const Q4Weights *w, int max_tokens);
/*
 * Feeds one token. logits: [vocab]. layer_out, if not NULL, receives the wide
 * hidden state after every layer: [L][hc * H]. final, if not NULL: [H].
 */
void q4_model_step(Q4Model *m, int token, float *logits, float *layer_out, float *final);

/* ----------------------------------------------------------- tokenizer */

typedef struct Q4Tok Q4Tok;

/* Loads a .q4t vocabulary. Exits with a message on any error. */
Q4Tok *q4_tok_open(const char *path);
/*
 * Encodes UTF-8 text. With allow_special, special token names in the text
 * (such as <|im_end|>) become their ids; otherwise they are ordinary text.
 * Returns the number of ids, which may exceed max; at most max are written.
 */
size_t q4_tok_encode(const Q4Tok *t, const char *text, size_t len, int allow_special, int *out, size_t max);
/* The bytes a token decodes to (not NUL-terminated); NULL for an unknown id. */
const char *q4_tok_bytes(const Q4Tok *t, int id, size_t *len);
/* Id of a special token by name, or -1. */
int q4_tok_special(const Q4Tok *t, const char *name);
int q4_tok_count(const Q4Tok *t);

void q4_die(const char *msg, const char *arg);

#endif
