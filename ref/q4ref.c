/*
 * q4ref: scalar float32 reference of the Qwen4-MoE text forward pass.
 *
 * Decodes one token at a time for a single sequence, keeping every piece of
 * state the model needs between tokens. It is the correctness baseline for the
 * optimised kernels: slow, portable C with no dependencies.
 *
 *   q4ref <fixture_dir>
 *
 * reads config.txt, weights.idx, weights.bin and tokens.txt from the fixture
 * directory, runs the tokens, and compares against layers_full.f32,
 * final_full.f32 and logits_step.f32 written by tools/make_tiny.py.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- config */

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
    char types[256];
    int64_t ng_size[64], ng_off[64], ng_mult[8];
} Config;

static void die(const char *msg, const char *arg) {
    fprintf(stderr, "q4ref: %s%s%s\n", msg, arg ? ": " : "", arg ? arg : "");
    exit(2);
}

static void parse_i64_list(const char *s, int64_t *out, int max) {
    int n = 0;
    while (*s && n < max) {
        out[n++] = strtoll(s, (char **)&s, 10);
        if (*s == ',') s++;
    }
}

static void load_config(const char *dir, Config *c) {
    char path[1024], line[4096];
    snprintf(path, sizeof path, "%s/config.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f) die("cannot open", path);
    memset(c, 0, sizeof *c);
    while (fgets(line, sizeof line, f)) {
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        char *v = eq + 1;
        v[strcspn(v, "\r\n")] = 0;
#define INT(name, field) if (!strcmp(line, name)) c->field = atoi(v)
        INT("vocab_size", vocab); INT("hidden_size", H); INT("num_layers", L);
        INT("num_heads", nh); INT("num_kv_heads", nkv); INT("head_dim", hd);
        INT("rope_dim", rope_dim);
        INT("lin_conv_kernel", lin_K); INT("lin_key_head_dim", lin_dk);
        INT("lin_value_head_dim", lin_dv); INT("lin_key_heads", lin_nk);
        INT("lin_value_heads", lin_nv);
        INT("moe_inter", moe_inter); INT("shared_inter", shared_inter);
        INT("num_experts", n_exp); INT("experts_per_tok", exp_k);
        INT("norm_topk_prob", norm_topk);
        INT("hc_count", hc); INT("hc_lowrank", hc_rank);
        INT("ple_layer", ple_layer); INT("ple_embed_dim", ple_E);
        INT("ple_conv_kernel", ple_K); INT("ngram_size", ngram);
        INT("heads_per_ngram", hpn);
        INT("idx_heads", idx_nh); INT("idx_head_dim", idx_hd);
        INT("idx_budget", idx_budget); INT("idx_ratio", idx_ratio);
        INT("eos", eos);
#undef INT
        if (!strcmp(line, "rope_theta")) c->rope_theta = atof(v);
        if (!strcmp(line, "rms_eps")) c->eps = (float)atof(v);
        if (!strcmp(line, "layer_types")) snprintf(c->types, sizeof c->types, "%s", v);
        if (!strcmp(line, "ngram_head_sizes")) parse_i64_list(v, c->ng_size, 64);
        if (!strcmp(line, "ngram_head_offsets")) parse_i64_list(v, c->ng_off, 64);
        if (!strcmp(line, "ngram_multipliers")) parse_i64_list(v, c->ng_mult, 8);
    }
    fclose(f);
    if (!c->H || !c->L || (int)strlen(c->types) != c->L) die("bad config", path);
}

/* --------------------------------------------------------------- weights */

typedef struct {
    char name[160];
    const float *data;
} Tensor;

static Tensor *g_tensors;
static int g_ntensors;

static void *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc(n ? n : 1);
    if (fread(buf, 1, n, f) != (size_t)n) die("short read", path);
    fclose(f);
    if (size) *size = n;
    return buf;
}

static void load_weights(const char *dir) {
    char path[1024], line[512];
    snprintf(path, sizeof path, "%s/weights.bin", dir);
    const char *blob = read_file(path, NULL);
    snprintf(path, sizeof path, "%s/weights.idx", dir);
    FILE *f = fopen(path, "r");
    if (!f) die("cannot open", path);
    int cap = 4096;
    g_tensors = calloc(cap, sizeof *g_tensors);
    while (fgets(line, sizeof line, f)) {
        char name[160], kind[8], shape[64];
        long long off;
        if (sscanf(line, "%159s %7s %63s %lld", name, kind, shape, &off) != 4) continue;
        if (strcmp(kind, "f32")) continue; /* integer buffers come from config.txt */
        if (g_ntensors == cap) die("too many tensors", NULL);
        snprintf(g_tensors[g_ntensors].name, 160, "%s", name);
        g_tensors[g_ntensors].data = (const float *)(blob + off);
        g_ntensors++;
    }
    fclose(f);
}

static const float *W(const char *fmt, int layer) {
    char name[160];
    snprintf(name, sizeof name, fmt, layer);
    for (int i = 0; i < g_ntensors; i++)
        if (!strcmp(g_tensors[i].name, name)) return g_tensors[i].data;
    die("missing tensor", name);
    return NULL;
}

/* ------------------------------------------------------------------ math */

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static float siluf(float x) { return x * sigmoidf(x); }
static float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

/* y[rows] = M[rows x cols] * x[cols] */
static void matvec(float *y, const float *M, const float *x, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        float acc = 0;
        const float *row = M + (size_t)r * cols;
        for (int c = 0; c < cols; c++) acc += row[c] * x[c];
        y[r] = acc;
    }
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
static void rope(float *x, int pos, const Config *c) {
    int half = c->rope_dim / 2;
    for (int i = 0; i < half; i++) {
        double inv_freq = 1.0 / pow(c->rope_theta, (double)(2 * i) / c->rope_dim);
        float ang = (float)pos * (float)inv_freq;
        float cs = cosf(ang), sn = sinf(ang);
        float a = x[i], b = x[i + half];
        x[i] = a * cs - b * sn;
        x[i + half] = b * cs + a * sn;
    }
}

/* ----------------------------------------------------------------- state */

typedef struct {
    /* linear attention */
    float *conv_hist; /* [lin_K - 1][conv_dim], oldest first */
    float *S;         /* [lin_nv][lin_dk][lin_dv] */
    /* indexed attention */
    float *K, *V;     /* [T][nkv][hd] */
    float *ckeys;     /* [T / ratio][idx_hd] compressed, normed, rotated keys */
    float *tail_sum;  /* [idx_hd] running sum of the keys in the open group */
} LayerState;

typedef struct {
    Config c;
    int T_max, pos;
    LayerState *ls;
    int *tokens;      /* every token fed so far, for the n-gram context */
    float *ple_hist;  /* [(ple_K - 1) * ngram][hc * H] normed gated values, oldest first */
    float *hs;        /* [hc * H] the wide residual streams */
} Model;

static void model_init(Model *m, int T_max) {
    Config *c = &m->c;
    int conv_dim = 2 * c->lin_nk * c->lin_dk + c->lin_nv * c->lin_dv;
    m->T_max = T_max;
    m->pos = 0;
    m->ls = calloc(c->L, sizeof *m->ls);
    for (int l = 0; l < c->L; l++) {
        LayerState *s = &m->ls[l];
        if (c->types[l] == 'L') {
            s->conv_hist = calloc((size_t)(c->lin_K - 1) * conv_dim, sizeof(float));
            s->S = calloc((size_t)c->lin_nv * c->lin_dk * c->lin_dv, sizeof(float));
        } else {
            s->K = calloc((size_t)T_max * c->nkv * c->hd, sizeof(float));
            s->V = calloc((size_t)T_max * c->nkv * c->hd, sizeof(float));
            s->ckeys = calloc((size_t)(T_max / c->idx_ratio + 1) * c->idx_hd, sizeof(float));
            s->tail_sum = calloc(c->idx_hd, sizeof(float));
        }
    }
    m->tokens = calloc(T_max, sizeof(int));
    m->ple_hist = calloc((size_t)(c->ple_K - 1) * c->ngram * c->hc * c->H, sizeof(float));
    m->hs = calloc((size_t)c->hc * c->H, sizeof(float));
}

/* --------------------------------------------------- hyper-connections */

/*
 * Mix the hc residual streams into one block input of size H.
 * mixed: [H]; inject: [hc] weights for writing the block output back
 * (NULL for the final mixer, which has no write-back).
 */
static void gated_residual(const Model *m, const char *prefix, int layer, const float *hs, float *mixed,
                           float *inject) {
    const Config *c = &m->c;
    int H = c->H, hc = c->hc, wide = hc * H, R = c->hc_rank;
    char fmt[160];
    float *n = malloc(sizeof(float) * wide), *up = malloc(sizeof(float) * wide);
    float *down = malloc(sizeof(float) * R);

    snprintf(fmt, sizeof fmt, "%s.hc_norm.weight", prefix);
    rmsnorm_wide(n, hs, W(fmt, layer), wide, H, c->eps);
    snprintf(fmt, sizeof fmt, "%s.input_mix_weight_down.weight", prefix);
    matvec(down, W(fmt, layer), n, R, wide);
    for (int i = 0; i < R; i++) down[i] = siluf(down[i] / hc);
    snprintf(fmt, sizeof fmt, "%s.input_mix_weight_up.weight", prefix);
    matvec(up, W(fmt, layer), down, wide, R);
    for (int i = 0; i < H; i++) {
        float acc = 0;
        for (int s = 0; s < hc; s++) acc += sigmoidf(up[s * H + i]) * n[s * H + i];
        mixed[i] = acc / hc;
    }
    if (inject) {
        snprintf(fmt, sizeof fmt, "%s.block_inject_weight.weight", prefix);
        matvec(inject, W(fmt, layer), n, hc, wide);
        for (int s = 0; s < hc; s++) inject[s] = 2.0f * sigmoidf(inject[s] / hc);
    }
    free(n); free(up); free(down);
}

static void inject_block(const Model *m, float *hs, const float *out, const float *inject) {
    int H = m->c.H;
    for (int s = 0; s < m->c.hc; s++)
        for (int i = 0; i < H; i++) hs[s * H + i] += out[i] * inject[s];
}

/* ------------------------------------------------------ linear attention */

static void linear_attention(Model *m, int l, const float *x, float *y) {
    const Config *c = &m->c;
    LayerState *s = &m->ls[l];
    int H = c->H, nk = c->lin_nk, nv = c->lin_nv, dk = c->lin_dk, dv = c->lin_dv, K = c->lin_K;
    int key_dim = nk * dk, value_dim = nv * dv, conv_dim = 2 * key_dim + value_dim, rep = nv / nk;

    float *qkv = malloc(sizeof(float) * conv_dim), *mixed = malloc(sizeof(float) * conv_dim);
    float *z = malloc(sizeof(float) * value_dim), *core = malloc(sizeof(float) * value_dim);
    float *a = malloc(sizeof(float) * nv), *b = malloc(sizeof(float) * nv);
    float *qn = malloc(sizeof(float) * dk), *kn = malloc(sizeof(float) * dk), *kv = malloc(sizeof(float) * dv);

    matvec(qkv, W("model.layers.%d.linear_attn.in_proj_qkv.weight", l), x, conv_dim, H);
    matvec(z, W("model.layers.%d.linear_attn.in_proj_z.weight", l), x, value_dim, H);
    matvec(b, W("model.layers.%d.linear_attn.in_proj_b.weight", l), x, nv, H);
    matvec(a, W("model.layers.%d.linear_attn.in_proj_a.weight", l), x, nv, H);

    /* causal depthwise conv over the last K inputs, then SiLU */
    const float *cw = W("model.layers.%d.linear_attn.conv1d.weight", l); /* [conv_dim][1][K] */
    for (int ch = 0; ch < conv_dim; ch++) {
        float acc = cw[ch * K + K - 1] * qkv[ch];
        for (int j = 0; j < K - 1; j++) acc += cw[ch * K + j] * s->conv_hist[j * conv_dim + ch];
        mixed[ch] = siluf(acc);
    }
    memmove(s->conv_hist, s->conv_hist + conv_dim, sizeof(float) * (size_t)(K - 2) * conv_dim);
    memcpy(s->conv_hist + (size_t)(K - 2) * conv_dim, qkv, sizeof(float) * conv_dim);

    const float *A_log = W("model.layers.%d.linear_attn.A_log", l);
    const float *dt_bias = W("model.layers.%d.linear_attn.dt_bias", l);
    const float *norm_w = W("model.layers.%d.linear_attn.norm.weight", l);
    const float *q = mixed, *k = mixed + key_dim, *v = mixed + 2 * key_dim;

    for (int h = 0; h < nv; h++) {
        const float *qh = q + (h / rep) * dk, *kh = k + (h / rep) * dk, *vh = v + h * dv;
        float qs = 0, ks = 0;
        for (int i = 0; i < dk; i++) { qs += qh[i] * qh[i]; ks += kh[i] * kh[i]; }
        float qi = 1.0f / sqrtf(qs + 1e-6f) / sqrtf((float)dk), ki = 1.0f / sqrtf(ks + 1e-6f);
        for (int i = 0; i < dk; i++) { qn[i] = qh[i] * qi; kn[i] = kh[i] * ki; }

        float decay = expf(-expf(A_log[h]) * softplusf(a[h] + dt_bias[h]));
        float beta = sigmoidf(b[h]);
        float *S = s->S + (size_t)h * dk * dv;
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
        for (int j = 0; j < dv; j++) out[j] = norm_w[j] * out[j] * inv * sigmoidf(z[h * dv + j]);
    }
    matvec(y, W("model.layers.%d.linear_attn.out_proj.weight", l), core, H, value_dim);
    free(qkv); free(mixed); free(z); free(core); free(a); free(b); free(qn); free(kn); free(kv);
}

/* ----------------------------------------------------- indexed attention */

/*
 * Pick the tokens this query may attend to: the tokens of the best-scoring
 * complete groups (at most budget / ratio groups) plus the open group.
 * Returns the count and fills sel[] with key/value positions.
 */
static int indexer_select(Model *m, int l, const float *x, int *sel) {
    const Config *c = &m->c;
    LayerState *s = &m->ls[l];
    int nih = c->idx_nh, d = c->idx_hd, ratio = c->idx_ratio, p = m->pos;
    float *qk = malloc(sizeof(float) * (nih + 1) * d), *q = malloc(sizeof(float) * nih * d);

    matvec(qk, W("model.layers.%d.self_attn.indexer.index_qk_proj.weight", l), x, (nih + 1) * d, c->H);
    rmsnorm(q, qk, W("model.layers.%d.self_attn.indexer.q_layernorm.weight", l), nih * d, d, c->eps);
    for (int h = 0; h < nih; h++) rope(q + h * d, p, c);

    /* fold this token's key into its group; close the group when it is full */
    const float *key = qk + nih * d;
    for (int i = 0; i < d; i++) s->tail_sum[i] += key[i];
    int complete = (p + 1) / ratio;
    if ((p + 1) % ratio == 0) {
        float *ck = s->ckeys + (size_t)(complete - 1) * d;
        for (int i = 0; i < d; i++) s->tail_sum[i] /= ratio;
        rmsnorm(ck, s->tail_sum, W("model.layers.%d.self_attn.indexer.k_layernorm.weight", l), d, d, c->eps);
        rope(ck, p + 1 - ratio, c); /* rotated at the position of the group's first token */
        memset(s->tail_sum, 0, sizeof(float) * d);
    }

    float *score = malloc(sizeof(float) * (complete + 1));
    for (int g = 0; g < complete; g++) {
        const float *ck = s->ckeys + (size_t)g * d;
        float total = 0;
        for (int h = 0; h < nih; h++) {
            float dot = 0;
            for (int i = 0; i < d; i++) dot += q[h * d + i] * ck[i];
            if (dot > 0) total += dot;
        }
        score[g] = total / sqrtf((float)d);
    }
    int want = c->idx_budget / ratio, n = 0;
    if (want > complete) want = complete;
    for (int k = 0; k < want; k++) {
        int best = -1;
        for (int g = 0; g < complete; g++)
            if (score[g] != -INFINITY && (best < 0 || score[g] > score[best])) best = g;
        score[best] = -INFINITY;
        for (int j = 0; j < ratio; j++) sel[n++] = best * ratio + j;
    }
    for (int t = complete * ratio; t <= p; t++) sel[n++] = t;
    free(qk); free(q); free(score);
    return n;
}

static void indexed_attention(Model *m, int l, const float *x, float *y) {
    const Config *c = &m->c;
    LayerState *s = &m->ls[l];
    int H = c->H, nh = c->nh, nkv = c->nkv, hd = c->hd, p = m->pos, grp = nh / nkv;

    float *qg = malloc(sizeof(float) * nh * hd * 2), *q = malloc(sizeof(float) * nh * hd);
    float *kraw = malloc(sizeof(float) * nkv * hd), *out = malloc(sizeof(float) * nh * hd);
    int *sel = malloc(sizeof(int) * (c->idx_budget + c->idx_ratio + 1));
    float *att = malloc(sizeof(float) * (c->idx_budget + c->idx_ratio + 1));

    /* q_proj yields, per head, the query followed by an output gate */
    matvec(qg, W("model.layers.%d.self_attn.q_proj.weight", l), x, nh * hd * 2, H);
    const float *qw = W("model.layers.%d.self_attn.q_norm.weight", l);
    for (int h = 0; h < nh; h++) {
        rmsnorm(q + h * hd, qg + h * hd * 2, qw, hd, hd, c->eps);
        rope(q + h * hd, p, c);
    }
    float *Kp = s->K + (size_t)p * nkv * hd, *Vp = s->V + (size_t)p * nkv * hd;
    matvec(kraw, W("model.layers.%d.self_attn.k_proj.weight", l), x, nkv * hd, H);
    rmsnorm(Kp, kraw, W("model.layers.%d.self_attn.k_norm.weight", l), nkv * hd, hd, c->eps);
    for (int h = 0; h < nkv; h++) rope(Kp + h * hd, p, c);
    matvec(Vp, W("model.layers.%d.self_attn.v_proj.weight", l), x, nkv * hd, H);

    int n = indexer_select(m, l, x, sel);
    float scale = 1.0f / sqrtf((float)hd);
    for (int h = 0; h < nh; h++) {
        int kvh = h / grp;
        float mx = -INFINITY, sum = 0;
        for (int j = 0; j < n; j++) {
            const float *kj = s->K + ((size_t)sel[j] * nkv + kvh) * hd;
            float dot = 0;
            for (int i = 0; i < hd; i++) dot += q[h * hd + i] * kj[i];
            att[j] = dot * scale;
            if (att[j] > mx) mx = att[j];
        }
        for (int j = 0; j < n; j++) { att[j] = expf(att[j] - mx); sum += att[j]; }
        for (int i = 0; i < hd; i++) out[h * hd + i] = 0;
        for (int j = 0; j < n; j++) {
            const float *vj = s->V + ((size_t)sel[j] * nkv + kvh) * hd;
            float w = att[j] / sum;
            for (int i = 0; i < hd; i++) out[h * hd + i] += w * vj[i];
        }
        for (int i = 0; i < hd; i++) out[h * hd + i] *= sigmoidf(qg[h * hd * 2 + hd + i]);
    }
    matvec(y, W("model.layers.%d.self_attn.o_proj.weight", l), out, H, nh * hd);
    free(qg); free(q); free(kraw); free(out); free(sel); free(att);
}

/* ------------------------------------------------------------------- MoE */

static void moe(const Model *m, int l, const float *x, float *y) {
    const Config *c = &m->c;
    int H = c->H, E = c->n_exp, mi = c->moe_inter, si = c->shared_inter;
    float *logit = malloc(sizeof(float) * E), *gu = malloc(sizeof(float) * 2 * (mi > si ? mi : si));
    float *act = malloc(sizeof(float) * (mi > si ? mi : si)), *o = malloc(sizeof(float) * H);

    /* shared expert, scaled by its own sigmoid gate */
    matvec(gu, W("model.layers.%d.mlp.shared_expert.gate_proj.weight", l), x, si, H);
    matvec(gu + si, W("model.layers.%d.mlp.shared_expert.up_proj.weight", l), x, si, H);
    for (int i = 0; i < si; i++) act[i] = siluf(gu[i]) * gu[si + i];
    matvec(o, W("model.layers.%d.mlp.shared_expert.down_proj.weight", l), act, H, si);
    float sg;
    matvec(&sg, W("model.layers.%d.mlp.shared_expert_gate.weight", l), x, 1, H);
    sg = sigmoidf(sg);
    for (int i = 0; i < H; i++) y[i] = sg * o[i];

    /* router: softmax over all experts, keep the top k, renormalise */
    matvec(logit, W("model.layers.%d.mlp.gate.weight", l), x, E, H);
    float mx = logit[0], sum = 0;
    for (int e = 1; e < E; e++) if (logit[e] > mx) mx = logit[e];
    for (int e = 0; e < E; e++) { logit[e] = expf(logit[e] - mx); sum += logit[e]; }
    for (int e = 0; e < E; e++) logit[e] /= sum;
    int top[64];
    float topw[64], wsum = 0;
    for (int k = 0; k < c->exp_k; k++) {
        int best = 0;
        for (int e = 1; e < E; e++) if (logit[e] > logit[best]) best = e;
        top[k] = best; topw[k] = logit[best]; wsum += logit[best];
        logit[best] = -1;
    }
    const float *GU = W("model.layers.%d.mlp.experts.gate_up_proj", l); /* [E][2*mi][H] */
    const float *DN = W("model.layers.%d.mlp.experts.down_proj", l);    /* [E][H][mi] */
    for (int k = 0; k < c->exp_k; k++) {
        float w = c->norm_topk ? topw[k] / wsum : topw[k];
        matvec(gu, GU + (size_t)top[k] * 2 * mi * H, x, 2 * mi, H);
        for (int i = 0; i < mi; i++) act[i] = siluf(gu[i]) * gu[mi + i];
        matvec(o, DN + (size_t)top[k] * H * mi, act, H, mi);
        for (int i = 0; i < H; i++) y[i] += w * o[i];
    }
    free(logit); free(gu); free(act); free(o);
}

/* ------------------------------------------------------------------- PLE */

/* Token `back` positions before the current one, or EOS once an EOS intervenes. */
static int64_t ngram_token(const Model *m, int back) {
    int p = m->pos, eos = m->c.eos;
    for (int s = 1; s <= back; s++)
        if (p - s < 0 || m->tokens[p - s] == eos) return eos;
    return m->tokens[p - back];
}

/* Adds the hashed n-gram features to every residual stream, in place. */
static void ple(Model *m, int l, float *hs) {
    const Config *c = &m->c;
    int H = c->H, hc = c->hc, wide = hc * H, E = c->ple_E, K = c->ple_K, dil = c->ngram;
    int heads = (c->ngram - 1) * c->hpn, hdim = E / heads, hist = (K - 1) * dil;
    float *emb = malloc(sizeof(float) * E), *key = malloc(sizeof(float) * wide);
    float *keyn = malloc(sizeof(float) * wide), *qn = malloc(sizeof(float) * wide);
    float *val = malloc(sizeof(float) * H), *gv = malloc(sizeof(float) * wide), *gvn = malloc(sizeof(float) * wide);

    const float *table = W("model.layers.%d.ple.ple_embedding.ngram_embedding.weight", l);
    for (int n = 2; n <= c->ngram; n++) {
        uint64_t mixed = (uint64_t)ngram_token(m, 0) * (uint64_t)c->ng_mult[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t)ngram_token(m, j) * (uint64_t)c->ng_mult[j];
        for (int h = (n - 2) * c->hpn; h < (n - 1) * c->hpn; h++) {
            int64_t r = (int64_t)mixed % c->ng_size[h];
            if (r < 0) r += c->ng_size[h];
            memcpy(emb + h * hdim, table + (size_t)(r + c->ng_off[h]) * hdim, sizeof(float) * hdim);
        }
    }

    matvec(key, W("model.layers.%d.ple.key_proj.weight", l), emb, wide, E);
    rmsnorm_wide(keyn, key, W("model.layers.%d.ple.norm_key.weight", l), wide, H, c->eps);
    matvec(val, W("model.layers.%d.ple.value_proj.weight", l), emb, H, E);
    rmsnorm_wide(qn, hs, W("model.layers.%d.ple.norm_query.weight", l), wide, H, c->eps);
    for (int s = 0; s < hc; s++) {
        float g = 0;
        for (int i = 0; i < H; i++) g += keyn[s * H + i] * qn[s * H + i];
        g /= sqrtf((float)H);
        float mag = sqrtf(fabsf(g) < 1e-6f ? 1e-6f : fabsf(g));
        g = sigmoidf(g > 0 ? mag : (g < 0 ? -mag : 0.0f));
        for (int i = 0; i < H; i++) gv[s * H + i] = g * val[i];
    }
    rmsnorm_wide(gvn, gv, W("model.layers.%d.ple.norm_conv.weight", l), wide, H, c->eps);

    /* dilated causal depthwise conv over the normed values, then SiLU */
    const float *cw = W("model.layers.%d.ple.conv1d.weight", l); /* [wide][1][K] */
    for (int ch = 0; ch < wide; ch++) {
        float acc = cw[ch * K + K - 1] * gvn[ch];
        for (int j = 0; j < K - 1; j++) {
            int age = (K - 1 - j) * dil; /* steps back from the current token */
            acc += cw[ch * K + j] * m->ple_hist[(size_t)(hist - age) * wide + ch];
        }
        hs[ch] += gv[ch] + siluf(acc);
    }
    memmove(m->ple_hist, m->ple_hist + wide, sizeof(float) * (size_t)(hist - 1) * wide);
    memcpy(m->ple_hist + (size_t)(hist - 1) * wide, gvn, sizeof(float) * wide);
    free(emb); free(key); free(keyn); free(qn); free(val); free(gv); free(gvn);
}

/* --------------------------------------------------------------- forward */

/*
 * Feed one token. logits: [vocab]. layer_out, if not NULL, receives the wide
 * hidden state after every layer: [L][hc * H]. final, if not NULL: [H].
 */
static void model_step(Model *m, int token, float *logits, float *layer_out, float *final) {
    const Config *c = &m->c;
    int H = c->H, wide = c->hc * H;
    float *x = malloc(sizeof(float) * H), *y = malloc(sizeof(float) * H), inject[16];

    if (m->pos >= m->T_max) die("context exhausted", NULL);
    m->tokens[m->pos] = token;
    const float *emb = W("model.embed_tokens.weight", 0) + (size_t)token * H;
    for (int s = 0; s < c->hc; s++) memcpy(m->hs + s * H, emb, sizeof(float) * H);

    for (int l = 0; l < c->L; l++) {
        if (l == c->ple_layer) ple(m, l, m->hs);

        gated_residual(m, "model.layers.%d.attn_hyper_connection", l, m->hs, x, inject);
        if (c->types[l] == 'L') linear_attention(m, l, x, y);
        else indexed_attention(m, l, x, y);
        inject_block(m, m->hs, y, inject);

        gated_residual(m, "model.layers.%d.mlp_hyper_connection", l, m->hs, x, inject);
        moe(m, l, x, y);
        inject_block(m, m->hs, y, inject);

        if (layer_out) memcpy(layer_out + (size_t)l * wide, m->hs, sizeof(float) * wide);
    }
    gated_residual(m, "model.hyper_connection_mixer", 0, m->hs, x, NULL);
    if (final) memcpy(final, x, sizeof(float) * H);
    matvec(logits, W("lm_head.weight", 0), x, c->vocab, H);
    m->pos++;
    free(x); free(y);
}

/* ------------------------------------------------------------------ main */

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float d = 0;
    for (size_t i = 0; i < n; i++) {
        float e = fabsf(a[i] - b[i]);
        if (!(e <= d)) d = e; /* also catches NaN */
    }
    return d;
}

int main(int argc, char **argv) {
    if (argc < 2) die("usage: q4ref <fixture_dir> [tolerance]", NULL);
    const char *dir = argv[1];
    float tol = argc > 2 ? (float)atof(argv[2]) : 2e-4f;
    char path[1024];
    Model m;
    load_config(dir, &m.c);
    load_weights(dir);
    const Config *c = &m.c;
    int H = c->H, wide = c->hc * H, V = c->vocab, L = c->L;

    snprintf(path, sizeof path, "%s/tokens.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f) die("cannot open", path);
    int tokens[65536], T = 0;
    while (T < 65536 && fscanf(f, "%d", &tokens[T]) == 1) T++;
    fclose(f);

    size_t sz;
    snprintf(path, sizeof path, "%s/logits_step.f32", dir);
    float *want_logits = read_file(path, &sz);
    if (sz != sizeof(float) * (size_t)T * V) die("unexpected size", path);
    snprintf(path, sizeof path, "%s/layers_full.f32", dir);
    float *want_layers = read_file(path, &sz);
    if (sz != sizeof(float) * (size_t)L * T * wide) die("unexpected size", path);
    snprintf(path, sizeof path, "%s/final_full.f32", dir);
    float *want_final = read_file(path, &sz);

    model_init(&m, T);
    float *logits = malloc(sizeof(float) * V), *layers = malloc(sizeof(float) * (size_t)L * wide);
    float *final = malloc(sizeof(float) * H), *layer_err = calloc(L, sizeof(float));
    float logit_err = 0, final_err = 0;
    int argmax_ok = 0, first_bad_t = -1, first_bad_l = -1;

    for (int t = 0; t < T; t++) {
        model_step(&m, tokens[t], logits, layers, final);
        for (int l = 0; l < L; l++) {
            float e = max_abs_diff(layers + (size_t)l * wide, want_layers + ((size_t)l * T + t) * wide, wide);
            if (!(e <= layer_err[l])) layer_err[l] = e;
            if (!(e <= tol) && first_bad_t < 0) { first_bad_t = t; first_bad_l = l; }
        }
        float e = max_abs_diff(final, want_final + (size_t)t * H, H);
        if (!(e <= final_err)) final_err = e;
        e = max_abs_diff(logits, want_logits + (size_t)t * V, V);
        if (!(e <= logit_err)) logit_err = e;
        int am = 0, wm = 0;
        for (int i = 1; i < V; i++) {
            if (logits[i] > logits[am]) am = i;
            if (want_logits[(size_t)t * V + i] > want_logits[(size_t)t * V + wm]) wm = i;
        }
        argmax_ok += am == wm;
    }

    printf("tokens %d, layers %d (%s), tolerance %g\n", T, L, c->types, tol);
    for (int l = 0; l < L; l++) printf("  layer %2d %c  max abs diff %.3e\n", l, c->types[l], layer_err[l]);
    printf("  final        max abs diff %.3e\n", final_err);
    printf("  logits       max abs diff %.3e\n", logit_err);
    printf("  argmax match %d / %d\n", argmax_ok, T);
    if (first_bad_t >= 0) printf("  first divergence: token %d, layer %d\n", first_bad_t, first_bad_l);
    int ok = first_bad_t < 0 && logit_err <= tol && argmax_ok == T;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
