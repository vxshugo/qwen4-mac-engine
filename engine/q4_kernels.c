/* Kernels: portable C versions and the dispatch to assembly where it exists. */
#include "q4.h"

void q4_dot2_i8_c(int32_t *hi, int32_t *lo, const int8_t *W, const int8_t *xhi, const int8_t *xlo, size_t rows,
                  size_t cols) {
    for (size_t r = 0; r < rows; r++) {
        const int8_t *w = W + r * cols;
        int32_t a = 0, b = 0;
        for (size_t c = 0; c < cols; c++) {
            a += (int32_t)w[c] * xhi[c];
            b += (int32_t)w[c] * xlo[c];
        }
        hi[r] = a;
        lo[r] = b;
    }
}

#if defined(__aarch64__) && !defined(Q4_NO_ASM)

/* q4_dot_a64.S; cols must be a non-zero multiple of 16. */
void q4_dot2_i8_neon(int32_t *hi, int32_t *lo, const int8_t *W, const int8_t *xhi, const int8_t *xlo, size_t rows,
                     size_t cols);

void q4_dot2_i8(int32_t *hi, int32_t *lo, const int8_t *W, const int8_t *xhi, const int8_t *xlo, size_t rows,
                size_t cols) {
    if (cols && cols % 16 == 0) q4_dot2_i8_neon(hi, lo, W, xhi, xlo, rows, cols);
    else q4_dot2_i8_c(hi, lo, W, xhi, xlo, rows, cols);
}

const char *q4_kernel_name(void) { return "aarch64 neon sdot"; }

#else

void q4_dot2_i8(int32_t *hi, int32_t *lo, const int8_t *W, const int8_t *xhi, const int8_t *xlo, size_t rows,
                size_t cols) {
    q4_dot2_i8_c(hi, lo, W, xhi, xlo, rows, cols);
}

const char *q4_kernel_name(void) { return "portable c"; }

#endif
