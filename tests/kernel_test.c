/* Checks that q4_dot2_i8 (assembly where available) equals the portable C
 * version bit for bit, over row and column counts that hit every code path.
 *
 * Every buffer handed to the kernel ends exactly at an inaccessible page, so
 * reading or writing even one byte past the end crashes the test. The weights
 * are a memory-mapped file whose last matrix can end at the end of the
 * mapping, so the kernel must never touch memory beyond its inputs. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../engine/q4.h"

static uint32_t state = 12345;
static int8_t rnd8(int extreme) {
    state = state * 1664525u + 1013904223u;
    if (extreme) return (state >> 24) & 1 ? 127 : -127; /* worst case for overflow */
    return (int8_t)((int)((state >> 16) % 255) - 127);
}

/* `bytes` of memory whose end is the start of an inaccessible page. Never freed. */
static void *edge(size_t bytes) {
    size_t page = (size_t)sysconf(_SC_PAGESIZE), span = (bytes + page - 1) / page * page;
    uint8_t *base = mmap(NULL, span + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED || mprotect(base + span, page, PROT_NONE)) { perror("mmap"); exit(2); }
    return base + span - bytes;
}

int main(void) {
    static const size_t row_counts[] = { 1, 2, 3, 4, 5, 7, 8, 9, 64, 131 };
    static const size_t col_counts[] = { 16, 32, 48, 256, 2048, 8192, 24, 100 }; /* last two: C fallback */
    int cases = 0, bad = 0;
    for (int extreme = 0; extreme < 2; extreme++)
        for (size_t ri = 0; ri < sizeof row_counts / sizeof *row_counts; ri++)
            for (size_t ci = 0; ci < sizeof col_counts / sizeof *col_counts; ci++) {
                size_t rows = row_counts[ri], cols = col_counts[ci];
                int8_t *W = edge(rows * cols), *xhi = edge(cols), *xlo = edge(cols);
                int32_t *hi = edge(4 * rows), *lo = edge(4 * rows);
                int32_t *rhi = malloc(4 * rows), *rlo = malloc(4 * rows);
                for (size_t i = 0; i < rows * cols; i++) W[i] = rnd8(extreme);
                for (size_t i = 0; i < cols; i++) { xhi[i] = rnd8(extreme); xlo[i] = rnd8(0); }
                q4_dot2_i8(hi, lo, W, xhi, xlo, rows, cols);
                q4_dot2_i8_c(rhi, rlo, W, xhi, xlo, rows, cols);
                int ok = !memcmp(hi, rhi, 4 * rows) && !memcmp(lo, rlo, 4 * rows);
                if (!ok) { printf("MISMATCH rows=%zu cols=%zu extreme=%d\n", rows, cols, extreme); bad++; }
                cases++;
                free(rhi); free(rlo);
            }
    printf("kernel %s: %d cases, %d mismatches\n%s\n", q4_kernel_name(), cases, bad, bad ? "FAIL" : "PASS");
    return bad != 0;
}
