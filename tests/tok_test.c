/* Encodes every case of a corpus file and prints the ids, one line per case.
 * Corpus: repeated [u32 length][u8 allow_special][bytes]. Used by test_tok.py. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../engine/q4.h"

int main(int argc, char **argv) {
    if (argc != 3) q4_die("usage: tok_test <vocab.q4t> <corpus.bin>", NULL);
    Q4Tok *t = q4_tok_open(argv[1]);
    FILE *f = fopen(argv[2], "rb");
    if (!f) q4_die("cannot open", argv[2]);
    uint32_t len;
    size_t cap = 1 << 16;
    char *text = malloc(cap);
    int *ids = malloc(sizeof(int) * cap);
    while (fread(&len, 4, 1, f) == 1) {
        int special = fgetc(f);
        if (len + 1 > cap) { cap = (size_t)len * 2 + 1; text = realloc(text, cap); ids = realloc(ids, sizeof(int) * cap); }
        if (len && fread(text, 1, len, f) != len) q4_die("truncated corpus", argv[2]);
        size_t n = q4_tok_encode(t, text, len, special, ids, cap);
        for (size_t i = 0; i < n; i++) printf(i ? " %d" : "%d", ids[i]);
        putchar('\n');
    }
    return 0;
}
