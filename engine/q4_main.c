/*
 * q4: text generation with the Qwen4-MoE engine.
 *
 *   q4 -m model.q4w -t vocab.q4t -p "question" [options]
 *
 *   -n N            most new tokens to generate (default 512)
 *   --think LEVEL   reasoning effort: off, low, high, xhigh (default high, as the model's own encoder)
 *   --system TEXT   extra system text, placed after the reasoning line
 *   --raw           send the prompt as is, special token names included, without the chat wrapping
 *   --temp T        temperature; 0 picks the most likely token (default 1.0)
 *   --top-k K       sample among the K most likely tokens (default 20)
 *   --top-p P       ... cut to the smallest set with probability P (default 0.95)
 *   --seed S        random seed (default: from the clock)
 *   --ctx N         context size in tokens (default: prompt + new tokens)
 *   --threads N     threads (default: the performance cores on a Mac, all processors elsewhere)
 *   --tokens "..."  prompt as token ids instead of text; no vocabulary needed
 *   --print-ids     print generated token ids, one per line, instead of text
 *   --dump-prompt   print the prompt's token ids and stop; needs no model
 *
 * The defaults for sampling are the ones in the model's generation_config.json.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "q4.h"

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t rng_state;
static double rng_uniform(void) { /* xorshift64*, in [0, 1) */
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return (double)((rng_state * 2685821657736338717ull) >> 11) / 9007199254740992.0;
}

typedef struct { float logit; int id; } Cand;

static int sample(const float *logits, int vocab, float temp, int top_k, float top_p, Cand *cand) {
    int best = 0;
    for (int i = 1; i < vocab; i++) if (logits[i] > logits[best]) best = i;
    if (temp <= 0) return best;
    if (top_k <= 0 || top_k > vocab) top_k = vocab;

    /* the top_k largest, in descending order, by insertion */
    int n = 0;
    for (int i = 0; i < vocab; i++) {
        if (n == top_k && logits[i] <= cand[n - 1].logit) continue;
        int j = n < top_k ? n++ : n - 1;
        while (j > 0 && cand[j - 1].logit < logits[i]) { cand[j] = cand[j - 1]; j--; }
        cand[j].logit = logits[i];
        cand[j].id = i;
    }
    double sum = 0, p[n > 0 ? n : 1];
    for (int i = 0; i < n; i++) { p[i] = exp((cand[i].logit - cand[0].logit) / temp); sum += p[i]; }
    double keep = 0, cut = top_p > 0 && top_p < 1 ? top_p * sum : sum;
    int m = 0;
    while (m < n && keep < cut) keep += p[m++];
    double r = rng_uniform() * keep;
    for (int i = 0; i < m; i++) {
        r -= p[i];
        if (r < 0) return cand[i].id;
    }
    return cand[m - 1].id;
}

int main(int argc, char **argv) {
    const char *model_path = NULL, *vocab_path = NULL, *prompt = NULL, *think = "high", *system_text = NULL;
    const char *token_list = NULL;
    int max_new = 512, top_k = 20, ctx = 0, raw = 0, print_ids = 0, dump_prompt = 0, threads = 0;
    float temp = 1.0f, top_p = 0.95f;
    rng_state = (uint64_t)time(NULL) * 0x9E3779B97F4A7C15ull | 1;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define VALUE() (i + 1 < argc ? argv[++i] : (q4_die("missing value for", a), ""))
        if (!strcmp(a, "-m")) model_path = VALUE();
        else if (!strcmp(a, "-t")) vocab_path = VALUE();
        else if (!strcmp(a, "-p")) prompt = VALUE();
        else if (!strcmp(a, "-n")) max_new = atoi(VALUE());
        else if (!strcmp(a, "--think")) think = VALUE();
        else if (!strcmp(a, "--system")) system_text = VALUE();
        else if (!strcmp(a, "--raw")) raw = 1;
        else if (!strcmp(a, "--temp")) temp = (float)atof(VALUE());
        else if (!strcmp(a, "--top-k")) top_k = atoi(VALUE());
        else if (!strcmp(a, "--top-p")) top_p = (float)atof(VALUE());
        else if (!strcmp(a, "--seed")) rng_state = strtoull(VALUE(), NULL, 10) * 0x9E3779B97F4A7C15ull | 1;
        else if (!strcmp(a, "--ctx")) ctx = atoi(VALUE());
        else if (!strcmp(a, "--threads")) threads = atoi(VALUE());
        else if (!strcmp(a, "--tokens")) token_list = VALUE();
        else if (!strcmp(a, "--print-ids")) print_ids = 1;
        else if (!strcmp(a, "--dump-prompt")) dump_prompt = 1;
        else q4_die("unknown option", a);
#undef VALUE
    }
    if ((!model_path && !dump_prompt) || (!prompt && !token_list))
        q4_die("usage: q4 -m model.q4w -t vocab.q4t -p \"prompt\" [options]", NULL);
    if (strcmp(think, "off") && strcmp(think, "low") && strcmp(think, "high") && strcmp(think, "xhigh"))
        q4_die("--think takes off, low, high or xhigh, not", think);

    Q4Tok *tok = vocab_path ? q4_tok_open(vocab_path) : NULL;
    if (!tok && (prompt || !print_ids)) q4_die("a vocabulary (-t) is needed for text input or output", NULL);

    /* ---- the prompt, as token ids */
    size_t cap = 1024, n_prompt = 0;
    if (prompt) cap += 4 * strlen(prompt) + (system_text ? 4 * strlen(system_text) : 0);
    if (token_list) cap += strlen(token_list);
    int *ids = malloc(sizeof(int) * cap);
    if (token_list) {
        for (const char *s = token_list; *s;) {
            char *end;
            long v = strtol(s, &end, 10);
            if (end == s) break;
            ids[n_prompt++] = (int)v;
            s = end;
        }
    } else if (raw) {
        n_prompt = q4_tok_encode(tok, prompt, strlen(prompt), 1, ids, cap);
    } else {
        /*
         * Qwen4 chat encoding, segment by segment as the reference encoder does:
         * protocol text may contain special tokens, message text may not.
         */
#define SEG(text, special) n_prompt += q4_tok_encode(tok, text, strlen(text), special, ids + n_prompt, cap - n_prompt)
        SEG("<|im_start|>system\n", 1);
        char effort[64];
        snprintf(effort, sizeof effort, "Reasoning effort is set to %s.", think);
        SEG(effort, 0);
        SEG("<|im_end|>\n", 1);
        if (system_text) {
            SEG("<|im_start|>system\n", 1);
            SEG(system_text, 0);
            SEG("<|im_end|>\n", 1);
        }
        SEG("<|im_start|>user\n", 1);
        SEG(prompt, 0);
        SEG("<|im_end|>\n", 1);
        SEG("<|im_start|>assistant\n", 1);
        SEG("<think>", 1);
        if (!strcmp(think, "off")) SEG("</think>", 1);
#undef SEG
    }
    if (dump_prompt) {
        for (size_t i = 0; i < n_prompt; i++) printf("%d\n", ids[i]);
        return 0;
    }
    if (!n_prompt) q4_die("empty prompt", NULL);

    Q4Weights w;
    q4_weights_open(&w, model_path);
    const Q4Config *c = &w.cfg;
    if (tok && q4_tok_count(tok) != c->vocab) q4_die("vocabulary and model sizes differ", vocab_path);
    if (ctx <= 0) ctx = (int)n_prompt + max_new;
    if ((int)n_prompt >= ctx) q4_die("the prompt does not fit the context", NULL);

    int stop_a = c->eos, stop_b = tok ? q4_tok_special(tok, "<|im_end|>") : -1;
    q4_pool_init(threads);
    Q4Model *m = q4_model_new(&w, ctx);
    float *logits = malloc(sizeof(float) * c->vocab);
    Cand *cand = malloc(sizeof(Cand) * (top_k > 0 && top_k < c->vocab ? top_k : c->vocab));

    double t0 = now();
    for (size_t i = 0; i < n_prompt; i++) q4_model_step(m, ids[i], logits, NULL, NULL);
    double t1 = now();

    int produced = 0;
    for (; produced < max_new && (int)n_prompt + produced < ctx; produced++) {
        int id = sample(logits, c->vocab, temp, top_k, top_p, cand);
        if (id == stop_a || id == stop_b) break;
        if (print_ids) printf("%d\n", id);
        else {
            size_t len;
            const char *bytes = q4_tok_bytes(tok, id, &len);
            if (bytes) fwrite(bytes, 1, len, stdout);
        }
        fflush(stdout);
        if ((int)n_prompt + produced + 1 >= ctx) { produced++; break; }
        q4_model_step(m, id, logits, NULL, NULL);
    }
    double t2 = now();
    if (!print_ids) putchar('\n');
    fprintf(stderr, "prompt: %zu tokens, %.2f s (%.1f tok/s); generated: %d tokens, %.2f s (%.1f tok/s); kernel: %s, %d threads\n",
            n_prompt, t1 - t0, n_prompt / (t1 - t0 + 1e-9), produced, t2 - t1, produced / (t2 - t1 + 1e-9),
            q4_kernel_name(), q4_pool_threads());
    return 0;
}
