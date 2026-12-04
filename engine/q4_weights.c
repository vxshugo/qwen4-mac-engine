/* .q4w loader: maps the file and resolves the tensor directory. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "q4.h"

void q4_die(const char *msg, const char *arg) {
    fprintf(stderr, "q4: %s%s%s\n", msg, arg ? ": " : "", arg ? arg : "");
    exit(2);
}

static void parse_list(const char *s, int64_t *out, int max) {
    int n = 0;
    while (*s && n < max) {
        char *end;
        out[n++] = strtoll(s, &end, 10);
        s = *end == ',' ? end + 1 : end;
    }
}

static void parse_config(Q4Config *c, const char *text, size_t len, const char *path) {
    char *copy = malloc(len + 1);
    memcpy(copy, text, len);
    copy[len] = 0;
    memset(c, 0, sizeof *c);
    for (char *line = strtok(copy, "\n"); line; line = strtok(NULL, "\n")) {
        char *v = strchr(line, '=');
        if (!v) continue;
        *v++ = 0;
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
        if (!strcmp(line, "ngram_head_sizes")) parse_list(v, c->ng_size, 64);
        if (!strcmp(line, "ngram_head_offsets")) parse_list(v, c->ng_off, 64);
        if (!strcmp(line, "ngram_multipliers")) parse_list(v, c->ng_mult, 8);
    }
    free(copy);
    if (!c->H || !c->L || (int)strlen(c->types) != c->L) q4_die("bad config in", path);
    if (c->hc > 16 || c->exp_k > 64 || (c->ngram - 1) * c->hpn > 64 || c->ngram > 8)
        q4_die("config exceeds built-in limits in", path);
}

static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

void q4_weights_open(Q4Weights *w, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) q4_die("cannot open", path);
    struct stat st;
    if (fstat(fd, &st) || st.st_size < 64) q4_die("cannot stat", path);
    w->size = (size_t)st.st_size;
    w->map = mmap(NULL, w->size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (w->map == MAP_FAILED) q4_die("cannot map", path);
    close(fd);

    const uint8_t *h = w->map;
    if (memcmp(h, "Q4W1", 4) || rd32(h + 4) != 1) q4_die("not a version 1 .q4w file", path);
    w->n = (int)rd32(h + 8);
    uint64_t cfg_off = rd64(h + 16), cfg_len = rd64(h + 24), dir_off = rd64(h + 32);
    if (cfg_off + cfg_len > w->size || dir_off + (uint64_t)w->n * 224 > w->size) q4_die("truncated file", path);
    parse_config(&w->cfg, (const char *)h + cfg_off, cfg_len, path);

    w->t = calloc(w->n, sizeof *w->t);
    for (int i = 0; i < w->n; i++) {
        const uint8_t *e = h + dir_off + (size_t)i * 224;
        Q4Tensor *t = &w->t[i];
        memcpy(t->name, e, 159);
        t->kind = rd32(e + 160);
        t->ndim = rd32(e + 164);
        size_t count = 1;
        for (uint32_t d = 0; d < 4; d++) {
            t->dim[d] = rd64(e + 168 + 8 * d);
            if (d < t->ndim) count *= t->dim[d];
        }
        t->cols = t->dim[t->ndim - 1];
        t->rows = count / t->cols;
        uint64_t data = rd64(e + 200), scale = rd64(e + 208);
        size_t bytes = t->kind == Q4_I8 ? count : count * 4;
        if (data + bytes > w->size || (t->kind == Q4_I8 && scale + t->rows * 4 > w->size))
            q4_die("tensor outside the file", t->name);
        if (t->kind == Q4_F32) t->f = (const float *)(h + data);
        else if (t->kind == Q4_I8) { t->q = (const int8_t *)(h + data); t->scale = (const float *)(h + scale); }
        else q4_die("unknown tensor kind", t->name);
    }
}

const Q4Tensor *q4_tensor(const Q4Weights *w, const char *fmt, int layer) {
    char name[160];
    snprintf(name, sizeof name, fmt, layer);
    for (int i = 0; i < w->n; i++)
        if (!strcmp(w->t[i].name, name)) return &w->t[i];
    q4_die("missing tensor", name);
    return NULL;
}
