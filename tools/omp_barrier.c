/* omp_barrier - cost of one OpenMP barrier, to explain flood-fill scaling.
 * usage: OMP_NUM_THREADS=8 omp_barrier
 */
#include <stdio.h>
#include <omp.h>

int main(void) {
    const int N = 20000;
    double t = omp_get_wtime();
    #pragma omp parallel
    for (int i = 0; i < N; i++) {
        #pragma omp barrier
    }
    printf("RESULT threads=%d barrier_us=%.2f\n", omp_get_max_threads(), (omp_get_wtime() - t) / N * 1e6);
    return 0;
}
