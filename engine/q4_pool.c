/*
 * Thread pool: one job at a time, split into chunks that the workers and the
 * calling thread take from a shared counter.
 *
 * A token needs several hundred short jobs, so workers spin briefly for the
 * next one before they go to sleep; waking a sleeping thread costs more than
 * most of these jobs take.
 */
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#include "q4.h"

#define SPIN_ROUNDS 20000

static struct {
    pthread_t *thread;
    int workers; /* threads besides the caller */
    pthread_mutex_t mu;
    pthread_cond_t cv;
    atomic_uint generation; /* bumped once per job */
    atomic_int sleepers;
    atomic_int running;     /* workers that have not finished the current job */
    atomic_size_t next;
    size_t count, chunk;
    Q4Job fn;
    void *arg;
    int stop;
} P = { .mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER };

static inline void relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("isb");
#elif defined(__x86_64__)
    __asm__ __volatile__("pause");
#endif
}

static void take_chunks(void) {
    for (;;) {
        size_t begin = atomic_fetch_add(&P.next, P.chunk);
        if (begin >= P.count) return;
        size_t end = begin + P.chunk < P.count ? begin + P.chunk : P.count;
        P.fn(P.arg, begin, end);
    }
}

static void *worker(void *unused) {
    (void)unused;
#if defined(__APPLE__)
    /* keeps the thread on the performance cores */
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    unsigned seen = 0;
    for (;;) {
        int spins = SPIN_ROUNDS;
        while (atomic_load(&P.generation) == seen && spins-- > 0) relax();
        if (atomic_load(&P.generation) == seen) {
            pthread_mutex_lock(&P.mu);
            atomic_fetch_add(&P.sleepers, 1);
            while (atomic_load(&P.generation) == seen && !P.stop) pthread_cond_wait(&P.cv, &P.mu);
            atomic_fetch_sub(&P.sleepers, 1);
            int stop = P.stop;
            pthread_mutex_unlock(&P.mu);
            if (stop) return NULL;
        }
        seen = atomic_load(&P.generation);
        take_chunks();
        atomic_fetch_sub(&P.running, 1);
    }
}

int q4_default_threads(void) {
#if defined(__APPLE__)
    int cores = 0;
    size_t size = sizeof cores;
    /* performance cores only; the efficiency cores slow a memory-bound job down */
    if (!sysctlbyname("hw.perflevel0.physicalcpu", &cores, &size, NULL, 0) && cores > 0) return cores;
#endif
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
}

void q4_pool_init(int threads) {
    if (P.thread) return;
    if (threads <= 0) threads = q4_default_threads();
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    P.workers = 0;
    if (threads < 2) return;
    P.thread = calloc(threads - 1, sizeof *P.thread);
    for (int i = 0; i < threads - 1; i++)
        if (!pthread_create(&P.thread[P.workers], NULL, worker, NULL)) P.workers++;
}

int q4_pool_threads(void) { return P.workers + 1; }

void q4_parallel(size_t count, size_t chunk, Q4Job fn, void *arg) {
    if (!count) return;
    if (!chunk) chunk = 1;
    if (!P.workers || count <= chunk) { fn(arg, 0, count); return; }
    P.fn = fn;
    P.arg = arg;
    P.count = count;
    P.chunk = chunk;
    atomic_store(&P.next, 0);
    atomic_store(&P.running, P.workers);
    atomic_fetch_add(&P.generation, 1);
    if (atomic_load(&P.sleepers)) {
        pthread_mutex_lock(&P.mu);
        pthread_cond_broadcast(&P.cv);
        pthread_mutex_unlock(&P.mu);
    }
    take_chunks();
    while (atomic_load(&P.running)) relax();
}
