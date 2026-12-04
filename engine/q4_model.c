/*
 * Forward pass of the Qwen4-MoE text model, one token at a time.
 *
 * Follows ref/q4ref.c step for step. The difference is how a matrix is
 * applied: float32 matrices as there, int8 matrices through the quantised
 * path in lin() below.
 *
 * Quantised path. The input vector x is rounded once to 15-bit integers,
 * x ~ s * v with |v| <= 16319, and v is split into two int8 parts,
 * v = 128 * hi + lo. Then  W x ~ scale[row] * s * (128 * (Wq . hi) + Wq . lo),
 * where both integer dot products come from one pass over the int8 row.
 * The integer part is exact, so every implementation of the kernel gives the
 * same bits.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "q4.h"

#define ACT_MAX 16319 /* 127 * 128 + 63 */

typedef struct { const float *norm; const Q4Tensor *down, *up, *inject; } HyperConn;

typedef struct {
    HyperConn attn_hc, mlp_hc;
    /* linear attention */
    const Q4Tensor *qkv, *z, *b, *a, *out;
    const float *conv, *A_log, *dt_bias, *norm_w;
    /* indexed attention */
    const Q4Tensor *q, *k, *v, *o, *idx_qk;
    const float *q_norm, *k_norm, *iq_norm, *ik_norm;
    /* MoE */
    const Q4Tensor *sh_gate, *sh_up, *sh_down, *sh_scale, *router, *exp_gu, *exp_down;
    /* PLE, on one layer only */
    const Q4Tensor *ng_table, *ple_key, *ple_value;
    const float *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv;
    /* state */
    float *conv_hist; /* [lin_K - 1][conv_dim], oldest first */
    float *S;         /* [lin_nv][lin_dk][lin_dv] */
    float *K, *V;     /* [T][nkv][hd] */
    float *ckeys;     /* [T / ratio][idx_hd] compressed, normed, rotated keys */
    float *tail_sum;  /* [idx_hd] running sum of the keys in the open group */
} Layer;

struct Q4Model {
    Q4Config c;
    const Q4Tensor *embed, *lm_head;
    HyperConn final_hc;
    Layer *layer;
    int T_max, pos;
    int *tokens;     /* every token fed so far, for the n-gram context */
    float *ple_hist; /* [(ple_K - 1) * ngram][hc * H] normed gated values, oldest first */
    float *hs;       /* [hc * H] the wide residual streams */
    float *rope_freq; /* [rope_dim / 2] */
    uint8_t *arena;  /* scratch, released at the end of every layer */
    size_t arena_top, arena_size;
};

/* A vector about to be multiplied by one or more matrices; quantised on first need. */
typedef struct { const float *x; size_t n; int ready; float s; int8_t *hi, *lo; } Act;

/* -------------------------------------------------------------- scratch */

static void *scratch(Q4Model *m, size_t bytes) {
    size_t at = (m->arena_top + 63) & ~(size_t)63;
    if (at + bytes > m->arena_size) q4_die("scratch arena exhausted", NULL);
    m->arena_top = at + bytes;
    return m->arena + at;
}
#define FLOATS(m, n) ((float *)scratch(m, sizeof(float) * (size_t)(n)))

/* ----------------------------------------------------------------- math */

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static float siluf(float x) { return x * sigmoidf(x); }
static float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

static void quantise(Q4Model *m, Act *a) {
    size_t n = a->n, padded = (n + 15) & ~(size_t)15;
    a->hi = scratch(m, padded);
    a->lo = scratch(m, padded);
    float peak = 0;
    for (size_t i = 0; i < n; i++) { float v = fabsf(a->x[i]); if (v > peak) peak = v; }
    a->s = peak > 0 ? peak / ACT_MAX : 1.0f;
    float inv = 1.0f / a->s;
    for (size_t i = 0; i < n; i++) {
        long v = lrintf(a->x[i] * inv);
        if (v > ACT_MAX) v = ACT_MAX;
        if (v < -ACT_MAX) v = -ACT_MAX;
        long hi = (v + 64 + 128 * 128) / 128 - 128; /* floor((v + 64) / 128) */
        a->hi[i] = (int8_t)hi;
        a->lo[i] = (int8_t)(v - hi * 128);
    }
    memset(a->hi + n, 0, padded - n);
    memset(a->lo + n, 0, padded - n);
    a->ready = 1;
}

/* One matrix-vector product, cut into row ranges for the thread pool. */
typedef struct { float *y; const Q4Tensor *t; size_t row0; const Act *a; int32_t *hi, *lo; } LinJob;

static void lin_job(void *arg, size_t begin, size_t end) {
    const LinJob *j = arg;
    const Q4Tensor *t = j->t;
    size_t cols = t->cols;
    if (t->kind == Q4_F32) {
        for (size_t r = begin; r < end; r++) {
            const float *row = t->f + (j->row0 + r) * cols;
            float acc = 0;
            for (size_t c = 0; c < cols; c++) acc += row[c] * j->a->x[c];
            j->y[r] = acc;
        }
        return;
    }
    q4_dot2_i8(j->hi + begin, j->lo + begin, t->q + (j->row0 + begin) * cols, j->a->hi, j->a->lo, end - begin, cols);
    const float *scale = t->scale + j->row0;
    float s = j->a->s;
    for (size_t r = begin; r < end; r++) j->y[r] = scale[r] * (s * (float)((int64_t)j->hi[r] * 128 + j->lo[r]));
}

/* Matrices smaller than this many weights are not worth handing to the pool. */
static size_t par_min = 1 << 18;

/* y[rows] = T[row0 .. row0 + rows) * a */
static void lin_rows(Q4Model *m, float *y, const Q4Tensor *t, size_t row0, size_t rows, Act *a) {
    size_t cols = t->cols;
    if (cols != a->n) q4_die("matrix and vector sizes differ", t->name);
    size_t mark = m->arena_top;
    LinJob job = { y, t, row0, a, NULL, NULL };
    if (t->kind == Q4_I8) {
        if (!a->ready) { quantise(m, a); mark = m->arena_top; }
        job.hi = scratch(m, sizeof(int32_t) * rows);
        job.lo = scratch(m, sizeof(int32_t) * rows);
    }
    int threads = q4_pool_threads();
    if (threads > 1 && rows * cols >= par_min) {
        /* a few chunks per thread, each a multiple of four rows and at least 64 KiB of weights */
        size_t chunk = rows / ((size_t)threads * 4) + 1, least = 65536 / cols + 1;
        if (chunk < least) chunk = least;
        chunk = (chunk + 3) & ~(size_t)3;
        q4_parallel(rows, chunk, lin_job, &job);
    } else {
        lin_job(&job, 0, rows);
    }
    m->arena_top = mark;
}

static void lin(Q4Model *m, float *y, const Q4Tensor *t, Act *a) { lin_rows(m, y, t, 0, t->rows, a); }

/* One row of a lookup table, as float. */
static void table_row(float *y, const Q4Tensor *t, size_t row) {
    if (t->kind == Q4_F32) { memcpy(y, t->f + row * t->cols, sizeof(float) * t->cols); return; }
    const int8_t *q = t->q + row * t->cols;
    float s = t->scale[row];
    for (size_t i = 0; i < t->cols; i++) y[i] = s * q[i];
}

/* RMSNorm over consecutive groups of `group` values; w: [group], shared by every group. */
static void rmsnorm(float *y, const float *x, const float *w, int n, int group, float eps) {
    for (int g = 0; g < n; g += group) {
        float ss = 0;
        for (int i = 0; i < group; i++) ss += x[g + i] * x[g + i];
        float inv = 1.0f / sqrtf(ss / group + eps);
        for (int i = 0; i < group; i++) y[g + i] = x[g + i] * inv * (1.0f + w[i]);
    }
}

/* Same, with a separate weight per group; w: [n]. */
static void rmsnorm_wide(float *y, const float *x, const float *w, int n, int group, float eps) {
    for (int g = 0; g < n; g += group) {
        float ss = 0;
        for (int i = 0; i < group; i++) ss += x[g + i] * x[g + i];
        float inv = 1.0f / sqrtf(ss / group + eps);
        for (int i = 0; i < group; i++) y[g + i] = x[g + i] * inv * (1.0f + w[g + i]);
    }
}

/* Rotary embedding on the first rope_dim values of x, in place. */
static void rope(const Q4Model *m, float *x, int pos) {
    int half = m->c.rope_dim / 2;
    for (int i = 0; i < half; i++) {
        float ang = (float)pos * m->rope_freq[i];
        float cs = cosf(ang), sn = sinf(ang);
        float a = x[i], b = x[i + half];
        x[i] = a * cs - b * sn;
        x[i + half] = b * cs + a * sn;
    }
}

/* ---------------------------------------------------- hyper-connections */

/*
 * Mixes the hc residual streams into one block input. mixed: [H];
 * inject: [hc] weights for writing the block output back (NULL for the
 * final mixer, which has no write-back).
 */
static void gated_residual(Q4Model *m, const HyperConn *h, const float *hs, float *mixed, float *inject) {
    const Q4Config *c = &m->c;
    int H = c->H, hc = c->hc, wide = hc * H, R = c->hc_rank;
    float *n = FLOATS(m, wide), *up = FLOATS(m, wide), *down = FLOATS(m, R);

    rmsnorm_wide(n, hs, h->norm, wide, H, c->eps);
    Act an = { n, (size_t)wide, 0, 0, NULL, NULL };
    lin(m, down, h->down, &an);
    for (int i = 0; i < R; i++) down[i] = siluf(down[i] / hc);
    Act ad = { down, (size_t)R, 0, 0, NULL, NULL };
    lin(m, up, h->up, &ad);
    for (int i = 0; i < H; i++) {
        float acc = 0;
        for (int s = 0; s < hc; s++) acc += sigmoidf(up[s * H + i]) * n[s * H + i];
        mixed[i] = acc / hc;
    }
    if (inject) {
        lin(m, inject, h->inject, &an);
        for (int s = 0; s < hc; s++) inject[s] = 2.0f * sigmoidf(inject[s] / hc);
    }
}

static void inject_block(const Q4Model *m, float *hs, const float *out, const float *inject) {
    int H = m->c.H;
    for (int s = 0; s < m->c.hc; s++)
        for (int i = 0; i < H; i++) hs[s * H + i] += out[i] * inject[s];
}

/* ------------------------------------------------------ linear attention */

static void linear_attention(Q4Model *m, Layer *L, const float *x, float *y) {
    const Q4Config *c = &m->c;
    int nk = c->lin_nk, nv = c->lin_nv, dk = c->lin_dk, dv = c->lin_dv, K = c->lin_K;
    int key_dim = nk * dk, value_dim = nv * dv, conv_dim = 2 * key_dim + value_dim, rep = nv / nk;
    float *qkv = FLOATS(m, conv_dim), *mixed = FLOATS(m, conv_dim), *z = FLOATS(m, value_dim);
    float *core = FLOATS(m, value_dim), *a = FLOATS(m, nv), *b = FLOATS(m, nv);
    float *qn = FLOATS(m, dk), *kn = FLOATS(m, dk), *kv = FLOATS(m, dv);

    Act ax = { x, (size_t)c->H, 0, 0, NULL, NULL };
    lin(m, qkv, L->qkv, &ax);
    lin(m, z, L->z, &ax);
    lin(m, b, L->b, &ax);
    lin(m, a, L->a, &ax);

    /* causal depthwise conv over the last K inputs, then SiLU */
    for (int ch = 0; ch < conv_dim; ch++) {
        float acc = L->conv[ch * K + K - 1] * qkv[ch];
        for (int j = 0; j < K - 1; j++) acc += L->conv[ch * K + j] * L->conv_hist[j * conv_dim + ch];
        mixed[ch] = siluf(acc);
    }
    memmove(L->conv_hist, L->conv_hist + conv_dim, sizeof(float) * (size_t)(K - 2) * conv_dim);
    memcpy(L->conv_hist + (size_t)(K - 2) * conv_dim, qkv, sizeof(float) * conv_dim);

    const float *q = mixed, *k = mixed + key_dim, *v = mixed + 2 * key_dim;
    for (int h = 0; h < nv; h++) {
        const float *qh = q + (h / rep) * dk, *kh = k + (h / rep) * dk, *vh = v + h * dv;
        float qs = 0, ks = 0;
        for (int i = 0; i < dk; i++) { qs += qh[i] * qh[i]; ks += kh[i] * kh[i]; }
        float qi = 1.0f / sqrtf(qs + 1e-6f) / sqrtf((float)dk), ki = 1.0f / sqrtf(ks + 1e-6f);
        for (int i = 0; i < dk; i++) { qn[i] = qh[i] * qi; kn[i] = kh[i] * ki; }

        float decay = expf(-expf(L->A_log[h]) * softplusf(a[h] + L->dt_bias[h]));
        float beta = sigmoidf(b[h]);
        float *S = L->S + (size_t)h * dk * dv;
        for (int i = 0; i < dk * dv; i++) S[i] *= decay;
        for (int j = 0; j < dv; j++) {
            float acc = 0;
            for (int i = 0; i < dk; i++) acc += S[i * dv + j] * kn[i];
            kv[j] = (vh[j] - acc) * beta;
        }
        for (int i = 0; i < dk; i++)
            for (int j = 0; j < dv; j++) S[i * dv + j] += kn[i] * kv[j];

        /* read out with the query, then the gated RMSNorm (plain weight, sigmoid gate) */
        float *out = core + h * dv, ss = 0;
        for (int j = 0; j < dv; j++) {
            float acc = 0;
            for (int i = 0; i < dk; i++) acc += S[i * dv + j] * qn[i];
            out[j] = acc;
            ss += acc * acc;
        }
        float inv = 1.0f / sqrtf(ss / dv + c->eps);
        for (int j = 0; j < dv; j++) out[j] = L->norm_w[j] * out[j] * inv * sigmoidf(z[h * dv + j]);
    }
    Act ac = { core, (size_t)value_dim, 0, 0, NULL, NULL };
    lin(m, y, L->out, &ac);
}

/* ----------------------------------------------------- indexed attention */

typedef struct { float score; int group; } Scored;

static int by_score(const void *a, const void *b) {
    const Scored *x = a, *y = b;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    return x->group - y->group;
}

/*
 * Picks the tokens this query may attend to: the tokens of the best-scoring
 * complete groups (at most budget / ratio groups) plus the open group.
 * Returns the count and fills sel[] with key/value positions.
 */
static int indexer_select(Q4Model *m, Layer *L, Act *ax, int *sel) {
    const Q4Config *c = &m->c;
    int nih = c->idx_nh, d = c->idx_hd, ratio = c->idx_ratio, p = m->pos;
    float *qk = FLOATS(m, (nih + 1) * d), *q = FLOATS(m, nih * d);

    lin(m, qk, L->idx_qk, ax);
    rmsnorm(q, qk, L->iq_norm, nih * d, d, c->eps);
    for (int h = 0; h < nih; h++) rope(m, q + h * d, p);

    /* fold this token's key into its group; close the group when it is full */
    const float *key = qk + nih * d;
    for (int i = 0; i < d; i++) L->tail_sum[i] += key[i];
    int complete = (p + 1) / ratio;
    if ((p + 1) % ratio == 0) {
        float *ck = L->ckeys + (size_t)(complete - 1) * d;
        for (int i = 0; i < d; i++) L->tail_sum[i] /= ratio;
        rmsnorm(ck, L->tail_sum, L->ik_norm, d, d, c->eps);
        rope(m, ck, p + 1 - ratio); /* rotated at the position of the group's first token */
        memset(L->tail_sum, 0, sizeof(float) * d);
    }

    int want = c->idx_budget / ratio, n = 0;
    if (complete <= want) {
        for (int t = 0; t < complete * ratio; t++) sel[n++] = t; /* everything fits the budget */
    } else {
        Scored *sc = scratch(m, sizeof(Scored) * complete);
        for (int g = 0; g < complete; g++) {
            const float *ck = L->ckeys + (size_t)g * d;
            float total = 0;
            for (int h = 0; h < nih; h++) {
                float dot = 0;
                for (int i = 0; i < d; i++) dot += q[h * d + i] * ck[i];
                if (dot > 0) total += dot;
            }
            sc[g].score = total;
            sc[g].group = g;
        }
        qsort(sc, complete, sizeof *sc, by_score);
        for (int k = 0; k < want; k++)
            for (int j = 0; j < ratio; j++) sel[n++] = sc[k].group * ratio + j;
    }
    for (int t = complete * ratio; t <= p; t++) sel[n++] = t;
    return n;
}

static void indexed_attention(Q4Model *m, Layer *L, const float *x, float *y) {
    const Q4Config *c = &m->c;
    int nh = c->nh, nkv = c->nkv, hd = c->hd, p = m->pos, grp = nh / nkv;
    int max_sel = c->idx_budget + c->idx_ratio;
    float *qg = FLOATS(m, nh * hd * 2), *q = FLOATS(m, nh * hd), *kraw = FLOATS(m, nkv * hd);
    float *out = FLOATS(m, nh * hd), *att = FLOATS(m, max_sel);
    int *sel = scratch(m, sizeof(int) * max_sel);

    /* q_proj yields, per head, the query followed by an output gate */
    Act ax = { x, (size_t)c->H, 0, 0, NULL, NULL };
    lin(m, qg, L->q, &ax);
    for (int h = 0; h < nh; h++) {
        rmsnorm(q + h * hd, qg + h * hd * 2, L->q_norm, hd, hd, c->eps);
        rope(m, q + h * hd, p);
    }
    float *Kp = L->K + (size_t)p * nkv * hd, *Vp = L->V + (size_t)p * nkv * hd;
    lin(m, kraw, L->k, &ax);
    rmsnorm(Kp, kraw, L->k_norm, nkv * hd, hd, c->eps);
    for (int h = 0; h < nkv; h++) rope(m, Kp + h * hd, p);
    lin(m, Vp, L->v, &ax);

    int n = indexer_select(m, L, &ax, sel);
    float scale = 1.0f / sqrtf((float)hd);
    for (int h = 0; h < nh; h++) {
        int kvh = h / grp;
        float mx = -INFINITY, sum = 0;
        for (int j = 0; j < n; j++) {
            const float *kj = L->K + ((size_t)sel[j] * nkv + kvh) * hd;
            float dot = 0;
            for (int i = 0; i < hd; i++) dot += q[h * hd + i] * kj[i];
            att[j] = dot * scale;
            if (att[j] > mx) mx = att[j];
        }
        for (int j = 0; j < n; j++) { att[j] = expf(att[j] - mx); sum += att[j]; }
        for (int i = 0; i < hd; i++) out[h * hd + i] = 0;
        for (int j = 0; j < n; j++) {
            const float *vj = L->V + ((size_t)sel[j] * nkv + kvh) * hd;
            float w = att[j] / sum;
            for (int i = 0; i < hd; i++) out[h * hd + i] += w * vj[i];
        }
        for (int i = 0; i < hd; i++) out[h * hd + i] *= sigmoidf(qg[h * hd * 2 + hd + i]);
    }
    Act ao = { out, (size_t)(nh * hd), 0, 0, NULL, NULL };
    lin(m, y, L->o, &ao);
}

/* ------------------------------------------------------------------- MoE */

static void moe(Q4Model *m, Layer *L, const float *x, float *y) {
    const Q4Config *c = &m->c;
    int H = c->H, E = c->n_exp, mi = c->moe_inter, si = c->shared_inter, big = mi > si ? mi : si;
    float *prob = FLOATS(m, E), *gu = FLOATS(m, 2 * big), *act = FLOATS(m, big), *o = FLOATS(m, H);
    Act ax = { x, (size_t)H, 0, 0, NULL, NULL };

    /* shared expert, scaled by its own sigmoid gate */
    lin(m, gu, L->sh_gate, &ax);
    lin(m, gu + si, L->sh_up, &ax);
    for (int i = 0; i < si; i++) act[i] = siluf(gu[i]) * gu[si + i];
    Act as = { act, (size_t)si, 0, 0, NULL, NULL };
    lin(m, o, L->sh_down, &as);
    float sg;
    lin(m, &sg, L->sh_scale, &ax);
    sg = sigmoidf(sg);
    for (int i = 0; i < H; i++) y[i] = sg * o[i];

    /* router: softmax over all experts, keep the top k, renormalise */
    lin(m, prob, L->router, &ax);
    float mx = prob[0], sum = 0;
    for (int e = 1; e < E; e++) if (prob[e] > mx) mx = prob[e];
    for (int e = 0; e < E; e++) { prob[e] = expf(prob[e] - mx); sum += prob[e]; }
    for (int e = 0; e < E; e++) prob[e] /= sum;
    int top[64];
    float topw[64], wsum = 0;
    for (int k = 0; k < c->exp_k; k++) {
        int best = 0;
        for (int e = 1; e < E; e++) if (prob[e] > prob[best]) best = e;
        top[k] = best; topw[k] = prob[best]; wsum += prob[best];
        prob[best] = -1;
    }
    for (int k = 0; k < c->exp_k; k++) {
        float w = c->norm_topk ? topw[k] / wsum : topw[k];
        lin_rows(m, gu, L->exp_gu, (size_t)top[k] * 2 * mi, 2 * mi, &ax);
        for (int i = 0; i < mi; i++) act[i] = siluf(gu[i]) * gu[mi + i];
        Act ae = { act, (size_t)mi, 0, 0, NULL, NULL };
        lin_rows(m, o, L->exp_down, (size_t)top[k] * H, H, &ae);
        for (int i = 0; i < H; i++) y[i] += w * o[i];
    }
}

/* ------------------------------------------------------------------- PLE */

/* Token `back` positions before the current one, or EOS once an EOS intervenes. */
static int64_t ngram_token(const Q4Model *m, int back) {
    int p = m->pos, eos = m->c.eos;
    for (int s = 1; s <= back; s++)
        if (p - s < 0 || m->tokens[p - s] == eos) return eos;
    return m->tokens[p - back];
}

/* Adds the hashed n-gram features to every residual stream, in place. */
static void ple(Q4Model *m, Layer *L, float *hs) {
    const Q4Config *c = &m->c;
    int H = c->H, hc = c->hc, wide = hc * H, E = c->ple_E, K = c->ple_K, dil = c->ngram;
    int heads = (c->ngram - 1) * c->hpn, hdim = E / heads, hist = (K - 1) * dil;
    float *emb = FLOATS(m, E), *key = FLOATS(m, wide), *keyn = FLOATS(m, wide), *qn = FLOATS(m, wide);
    float *val = FLOATS(m, H), *gv = FLOATS(m, wide), *gvn = FLOATS(m, wide);

    for (int n = 2; n <= c->ngram; n++) {
        uint64_t mixed = (uint64_t)ngram_token(m, 0) * (uint64_t)c->ng_mult[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t)ngram_token(m, j) * (uint64_t)c->ng_mult[j];
        for (int h = (n - 2) * c->hpn; h < (n - 1) * c->hpn; h++) {
            int64_t r = (int64_t)mixed % c->ng_size[h];
            if (r < 0) r += c->ng_size[h];
            table_row(emb + h * hdim, L->ng_table, (size_t)(r + c->ng_off[h]));
        }
    }

    Act ae = { emb, (size_t)E, 0, 0, NULL, NULL };
    lin(m, key, L->ple_key, &ae);
    rmsnorm_wide(keyn, key, L->ple_norm_key, wide, H, c->eps);
    lin(m, val, L->ple_value, &ae);
    rmsnorm_wide(qn, hs, L->ple_norm_query, wide, H, c->eps);
    for (int s = 0; s < hc; s++) {
        float g = 0;
        for (int i = 0; i < H; i++) g += keyn[s * H + i] * qn[s * H + i];
        g /= sqrtf((float)H);
        float mag = sqrtf(fabsf(g) < 1e-6f ? 1e-6f : fabsf(g));
        g = sigmoidf(g > 0 ? mag : (g < 0 ? -mag : 0.0f));
        for (int i = 0; i < H; i++) gv[s * H + i] = g * val[i];
    }
    rmsnorm_wide(gvn, gv, L->ple_norm_conv, wide, H, c->eps);

    /* dilated causal depthwise conv over the normed values, then SiLU */
    for (int ch = 0; ch < wide; ch++) {
        float acc = L->ple_conv[ch * K + K - 1] * gvn[ch];
        for (int j = 0; j < K - 1; j++) {
            int age = (K - 1 - j) * dil; /* steps back from the current token */
            acc += L->ple_conv[ch * K + j] * m->ple_hist[(size_t)(hist - age) * wide + ch];
        }
        hs[ch] += gv[ch] + siluf(acc);
    }
    memmove(m->ple_hist, m->ple_hist + wide, sizeof(float) * (size_t)(hist - 1) * wide);
    memcpy(m->ple_hist + (size_t)(hist - 1) * wide, gvn, sizeof(float) * wide);
}

/* ----------------------------------------------------------------- setup */

static const float *vec(const Q4Weights *w, const char *fmt, int layer, size_t n) {
    const Q4Tensor *t = q4_tensor(w, fmt, layer);
    if (t->kind != Q4_F32 || t->rows * t->cols != n) q4_die("unexpected shape or kind", t->name);
    return t->f;
}

static const Q4Tensor *mat(const Q4Weights *w, const char *fmt, int layer, size_t rows, size_t cols) {
    const Q4Tensor *t = q4_tensor(w, fmt, layer);
    if (t->rows != rows || t->cols != cols) q4_die("unexpected shape", t->name);
    return t;
}

static void hyper_conn(const Q4Weights *w, HyperConn *h, const char *prefix, int layer, int with_inject) {
    const Q4Config *c = &w->cfg;
    size_t wide = (size_t)c->hc * c->H;
    char fmt[160];
#define NAME(suffix) (snprintf(fmt, sizeof fmt, "%s." suffix, prefix), fmt)
    h->norm = vec(w, NAME("hc_norm.weight"), layer, wide);
    h->down = mat(w, NAME("input_mix_weight_down.weight"), layer, c->hc_rank, wide);
    h->up = mat(w, NAME("input_mix_weight_up.weight"), layer, wide, c->hc_rank);
    h->inject = with_inject ? mat(w, NAME("block_inject_weight.weight"), layer, c->hc, wide) : NULL;
#undef NAME
}

Q4Model *q4_model_new(const Q4Weights *w, int max_tokens) {
    Q4Model *m = calloc(1, sizeof *m);
    m->c = w->cfg;
    if (getenv("Q4_PAR_MIN")) par_min = (size_t)strtoull(getenv("Q4_PAR_MIN"), NULL, 10); /* for tests */
    const Q4Config *c = &m->c;
    size_t H = c->H, wide = (size_t)c->hc * H;
    size_t key_dim = (size_t)c->lin_nk * c->lin_dk, value_dim = (size_t)c->lin_nv * c->lin_dv;
    size_t conv_dim = 2 * key_dim + value_dim, attn_dim = (size_t)c->nh * c->hd, kv_dim = (size_t)c->nkv * c->hd;
    size_t idx_dim = (size_t)(c->idx_nh + 1) * c->idx_hd;

    m->embed = mat(w, "model.embed_tokens.weight", 0, c->vocab, H);
    m->lm_head = mat(w, "lm_head.weight", 0, c->vocab, H);
    hyper_conn(w, &m->final_hc, "model.hyper_connection_mixer", 0, 0);
    m->layer = calloc(c->L, sizeof *m->layer);
    for (int l = 0; l < c->L; l++) {
        Layer *L = &m->layer[l];
        hyper_conn(w, &L->attn_hc, "model.layers.%d.attn_hyper_connection", l, 1);
        hyper_conn(w, &L->mlp_hc, "model.layers.%d.mlp_hyper_connection", l, 1);
        if (c->types[l] == 'L') {
            L->qkv = mat(w, "model.layers.%d.linear_attn.in_proj_qkv.weight", l, conv_dim, H);
            L->z = mat(w, "model.layers.%d.linear_attn.in_proj_z.weight", l, value_dim, H);
            L->b = mat(w, "model.layers.%d.linear_attn.in_proj_b.weight", l, c->lin_nv, H);
            L->a = mat(w, "model.layers.%d.linear_attn.in_proj_a.weight", l, c->lin_nv, H);
            L->out = mat(w, "model.layers.%d.linear_attn.out_proj.weight", l, H, value_dim);
            L->conv = vec(w, "model.layers.%d.linear_attn.conv1d.weight", l, conv_dim * c->lin_K);
            L->A_log = vec(w, "model.layers.%d.linear_attn.A_log", l, c->lin_nv);
            L->dt_bias = vec(w, "model.layers.%d.linear_attn.dt_bias", l, c->lin_nv);
            L->norm_w = vec(w, "model.layers.%d.linear_attn.norm.weight", l, c->lin_dv);
            L->conv_hist = calloc((size_t)(c->lin_K - 1) * conv_dim, sizeof(float));
            L->S = calloc((size_t)c->lin_nv * c->lin_dk * c->lin_dv, sizeof(float));
        } else {
            L->q = mat(w, "model.layers.%d.self_attn.q_proj.weight", l, attn_dim * 2, H);
            L->k = mat(w, "model.layers.%d.self_attn.k_proj.weight", l, kv_dim, H);
            L->v = mat(w, "model.layers.%d.self_attn.v_proj.weight", l, kv_dim, H);
            L->o = mat(w, "model.layers.%d.self_attn.o_proj.weight", l, H, attn_dim);
            L->idx_qk = mat(w, "model.layers.%d.self_attn.indexer.index_qk_proj.weight", l, idx_dim, H);
            L->q_norm = vec(w, "model.layers.%d.self_attn.q_norm.weight", l, c->hd);
            L->k_norm = vec(w, "model.layers.%d.self_attn.k_norm.weight", l, c->hd);
            L->iq_norm = vec(w, "model.layers.%d.self_attn.indexer.q_layernorm.weight", l, c->idx_hd);
            L->ik_norm = vec(w, "model.layers.%d.self_attn.indexer.k_layernorm.weight", l, c->idx_hd);
            L->K = calloc((size_t)max_tokens * kv_dim, sizeof(float));
            L->V = calloc((size_t)max_tokens * kv_dim, sizeof(float));
            L->ckeys = calloc((size_t)(max_tokens / c->idx_ratio + 1) * c->idx_hd, sizeof(float));
            L->tail_sum = calloc(c->idx_hd, sizeof(float));
        }
        L->sh_gate = mat(w, "model.layers.%d.mlp.shared_expert.gate_proj.weight", l, c->shared_inter, H);
        L->sh_up = mat(w, "model.layers.%d.mlp.shared_expert.up_proj.weight", l, c->shared_inter, H);
        L->sh_down = mat(w, "model.layers.%d.mlp.shared_expert.down_proj.weight", l, H, c->shared_inter);
        L->sh_scale = mat(w, "model.layers.%d.mlp.shared_expert_gate.weight", l, 1, H);
        L->router = mat(w, "model.layers.%d.mlp.gate.weight", l, c->n_exp, H);
        L->exp_gu = mat(w, "model.layers.%d.mlp.experts.gate_up_proj", l, (size_t)c->n_exp * 2 * c->moe_inter, H);
        L->exp_down = mat(w, "model.layers.%d.mlp.experts.down_proj", l, (size_t)c->n_exp * H, c->moe_inter);
        if (l == c->ple_layer) {
            int heads = (c->ngram - 1) * c->hpn;
            L->ng_table = q4_tensor(w, "model.layers.%d.ple.ple_embedding.ngram_embedding.weight", l);
            if (L->ng_table->cols != (size_t)(c->ple_E / heads)) q4_die("unexpected shape", L->ng_table->name);
            L->ple_key = mat(w, "model.layers.%d.ple.key_proj.weight", l, wide, c->ple_E);
            L->ple_value = mat(w, "model.layers.%d.ple.value_proj.weight", l, H, c->ple_E);
            L->ple_norm_key = vec(w, "model.layers.%d.ple.norm_key.weight", l, wide);
            L->ple_norm_query = vec(w, "model.layers.%d.ple.norm_query.weight", l, wide);
            L->ple_norm_conv = vec(w, "model.layers.%d.ple.norm_conv.weight", l, wide);
            L->ple_conv = vec(w, "model.layers.%d.ple.conv1d.weight", l, wide * c->ple_K);
        }
    }

    m->T_max = max_tokens;
    m->tokens = calloc(max_tokens, sizeof(int));
    m->ple_hist = calloc((size_t)(c->ple_K - 1) * c->ngram * wide, sizeof(float));
    m->hs = calloc(wide, sizeof(float));
    m->rope_freq = calloc(c->rope_dim / 2 + 1, sizeof(float));
    for (int i = 0; i < c->rope_dim / 2; i++)
        m->rope_freq[i] = (float)(1.0 / pow(c->rope_theta, (double)(2 * i) / c->rope_dim));

    /* generous bound on what one layer or the output head needs at once */
    size_t biggest = wide;
    if (conv_dim > biggest) biggest = conv_dim;
    if (attn_dim * 2 > biggest) biggest = attn_dim * 2;
    m->arena_size = 64 * biggest * sizeof(float) + (size_t)c->vocab * 2 * sizeof(int32_t)
        + (size_t)(max_tokens / c->idx_ratio + 1) * sizeof(Scored) + (1 << 20);
    m->arena = malloc(m->arena_size);
    if (!m->arena) q4_die("out of memory", NULL);
    return m;
}

/* --------------------------------------------------------------- forward */

void q4_model_step(Q4Model *m, int token, float *logits, float *layer_out, float *final) {
    const Q4Config *c = &m->c;
    int H = c->H, wide = c->hc * H;
    float inject[16];

    if (m->pos >= m->T_max) q4_die("context exhausted", NULL);
    if (token < 0 || token >= c->vocab) q4_die("token id out of range", NULL);
    m->tokens[m->pos] = token;
    table_row(m->hs, m->embed, (size_t)token);
    for (int s = 1; s < c->hc; s++) memcpy(m->hs + s * H, m->hs, sizeof(float) * H);

    for (int l = 0; l < c->L; l++) {
        Layer *L = &m->layer[l];
        m->arena_top = 0;
        float *x = FLOATS(m, H), *y = FLOATS(m, H);

        if (l == c->ple_layer) ple(m, L, m->hs);

        gated_residual(m, &L->attn_hc, m->hs, x, inject);
        if (c->types[l] == 'L') linear_attention(m, L, x, y);
        else indexed_attention(m, L, x, y);
        inject_block(m, m->hs, y, inject);

        gated_residual(m, &L->mlp_hc, m->hs, x, inject);
        moe(m, L, x, y);
        inject_block(m, m->hs, y, inject);

        if (layer_out) memcpy(layer_out + (size_t)l * wide, m->hs, sizeof(float) * wide);
    }
    m->arena_top = 0;
    float *x = FLOATS(m, H);
    gated_residual(m, &m->final_hc, m->hs, x, NULL);
    if (final) memcpy(final, x, sizeof(float) * H);
    Act ax = { x, (size_t)H, 0, 0, NULL, NULL };
    lin(m, logits, m->lm_head, &ax);
    m->pos++;
}
