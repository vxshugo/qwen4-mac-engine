// q4_dot2_i8_neon: two int8 dot products per weight row in one pass.
//
//   void q4_dot2_i8_neon(int32_t *hi, int32_t *lo, const int8_t *W,
//                        const int8_t *xhi, const int8_t *xlo,
//                        size_t rows, size_t cols);
//
//   hi[r] = sum_c W[r][c] * xhi[c],  lo[r] = sum_c W[r][c] * xlo[c]
//
// cols is a non-zero multiple of 16. Rows go four at a time so that each
// 16-byte piece of xhi/xlo is loaded once for four weight rows; the remaining
// rows go one at a time. Needs the ARMv8.2 dot-product extension (SDOT).
//
//   x0 hi  x1 lo  x2 W  x3 xhi  x4 xlo  x5 rows  x6 cols

#if defined(__APPLE__)
#define SYM(name) _##name
#else
#define SYM(name) name
#endif

        .arch   armv8.2-a+dotprod
        .text
        .globl  SYM(q4_dot2_i8_neon)
        .p2align 4
SYM(q4_dot2_i8_neon):
1:      // ---- four rows
        cmp     x5, #4
        b.lo    3f
        add     x9, x2, x6              // row 1
        add     x10, x9, x6             // row 2
        add     x11, x10, x6            // row 3
        movi    v16.4s, #0              // hi sums, rows 0..3
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        movi    v20.4s, #0              // lo sums, rows 0..3
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        mov     x12, x3
        mov     x13, x4
        mov     x14, x6
2:      ldr     q0, [x12], #16          // xhi
        ldr     q1, [x13], #16          // xlo
        ldr     q2, [x2], #16
        ldr     q3, [x9], #16
        ldr     q4, [x10], #16
        ldr     q5, [x11], #16
        sdot    v16.4s, v2.16b, v0.16b
        sdot    v20.4s, v2.16b, v1.16b
        sdot    v17.4s, v3.16b, v0.16b
        sdot    v21.4s, v3.16b, v1.16b
        sdot    v18.4s, v4.16b, v0.16b
        sdot    v22.4s, v4.16b, v1.16b
        sdot    v19.4s, v5.16b, v0.16b
        sdot    v23.4s, v5.16b, v1.16b
        subs    x14, x14, #16
        b.ne    2b
        addv    s16, v16.4s
        addv    s17, v17.4s
        addv    s18, v18.4s
        addv    s19, v19.4s
        addv    s20, v20.4s
        addv    s21, v21.4s
        addv    s22, v22.4s
        addv    s23, v23.4s
        str     s16, [x0], #4
        str     s17, [x0], #4
        str     s18, [x0], #4
        str     s19, [x0], #4
        str     s20, [x1], #4
        str     s21, [x1], #4
        str     s22, [x1], #4
        str     s23, [x1], #4
        mov     x2, x11                 // x11 now points past row 3
        sub     x5, x5, #4
        b       1b

3:      // ---- one row
        cbz     x5, 5f
        movi    v16.4s, #0
        movi    v20.4s, #0
        mov     x12, x3
        mov     x13, x4
        mov     x14, x6
4:      ldr     q0, [x12], #16
        ldr     q1, [x13], #16
        ldr     q2, [x2], #16
        sdot    v16.4s, v2.16b, v0.16b
        sdot    v20.4s, v2.16b, v1.16b
        subs    x14, x14, #16
        b.ne    4b
        addv    s16, v16.4s
        addv    s20, v20.4s
        str     s16, [x0], #4
        str     s20, [x1], #4
        sub     x5, x5, #1
        b       3b
5:      ret
