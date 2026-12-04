/*
 * q4check: runs the engine over a fixture and compares with the reference.
 *
 *   q4check <weights.q4w> <fixture_dir> [layer_tol logit_tol min_argmax_fraction]
 *
 * With float32 weights the engine must match the PyTorch reference to float
 * rounding. With int8 weights it is compared against the same float reference,
 * so the tolerances then bound the quantisation error.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "q4.h"

static float *read_floats(const char *dir, const char *name, size_t want) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) q4_die("cannot open", path);
    float *buf = malloc(sizeof(float) * want);
    if (fread(buf, sizeof(float), want, f) != want || fgetc(f) != EOF) q4_die("unexpected size", path);
    fclose(f);
    return buf;
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float d = 0;
    for (size_t i = 0; i < n; i++) {
        float e = fabsf(a[i] - b[i]);
        if (!(e <= d)) d = e; /* also catches NaN */
    }
    return d;
}

int main(int argc, char **argv) {
    if (argc < 3) q4_die("usage: q4check <weights.q4w> <fixture_dir> [layer_tol logit_tol min_argmax]", NULL);
    const char *dir = argv[2];
    float layer_tol = argc > 3 ? (float)atof(argv[3]) : 2e-4f;
    float logit_tol = argc > 4 ? (float)atof(argv[4]) : 2e-4f;
    float min_argmax = argc > 5 ? (float)atof(argv[5]) : 1.0f;

    Q4Weights w;
    q4_weights_open(&w, argv[1]);
    const Q4Config *c = &w.cfg;
    int H = c->H, wide = c->hc * H, V = c->vocab, L = c->L;

    char path[1024];
    snprintf(path, sizeof path, "%s/tokens.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f) q4_die("cannot open", path);
    static int tokens[65536];
    int T = 0;
    while (T < 65536 && fscanf(f, "%d", &tokens[T]) == 1) T++;
    fclose(f);

    float *want_logits = read_floats(dir, "logits_step.f32", (size_t)T * V);
    float *want_layers = read_floats(dir, "layers_full.f32", (size_t)L * T * wide);
    float *want_final = read_floats(dir, "final_full.f32", (size_t)T * H);

    if (getenv("Q4_THREADS")) q4_pool_init(atoi(getenv("Q4_THREADS")));
    Q4Model *m = q4_model_new(&w, T);
    float *logits = malloc(sizeof(float) * V), *layers = malloc(sizeof(float) * (size_t)L * wide);
    float *final = malloc(sizeof(float) * H), *layer_err = calloc(L, sizeof(float));
    float logit_err = 0, final_err = 0;
    int argmax_ok = 0;
    for (int t = 0; t < T; t++) {
        q4_model_step(m, tokens[t], logits, layers, final);
        for (int l = 0; l < L; l++) {
            float e = max_abs_diff(layers + (size_t)l * wide, want_layers + ((size_t)l * T + t) * wide, wide);
            if (!(e <= layer_err[l])) layer_err[l] = e;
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

    int quantised = 0;
    for (int i = 0; i < w.n; i++) quantised += w.t[i].kind == Q4_I8;
    printf("weights: %d tensors, %d int8; kernel: %s; threads: %d\n", w.n, quantised, q4_kernel_name(),
           q4_pool_threads());
    if (getenv("Q4_DUMP")) { /* raw logits of the last token, to compare runs bit for bit */
        FILE *d = fopen(getenv("Q4_DUMP"), "wb");
        if (d) { fwrite(logits, sizeof(float), V, d); fwrite(layers, sizeof(float), (size_t)L * wide, d); fclose(d); }
    }
    printf("tokens %d, layers %d (%s)\n", T, L, c->types);
    int ok = 1;
    for (int l = 0; l < L; l++) {
        printf("  layer %2d %c  max abs diff %.3e\n", l, c->types[l], layer_err[l]);
        ok &= layer_err[l] <= layer_tol;
    }
    printf("  final        max abs diff %.3e\n", final_err);
    printf("  logits       max abs diff %.3e  (limit %g)\n", logit_err, logit_tol);
    printf("  argmax match %d / %d  (need %.0f%%)\n", argmax_ok, T, min_argmax * 100);
    ok &= logit_err <= logit_tol && argmax_ok >= min_argmax * T;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
