/* OpenMP flood fill - an iterative computation with a global convergence test.
 * usage: OMP_NUM_THREADS=4 flood_omp <input> <output> <depth_m>
 *
 * One parallel region is opened for the whole simulation (not one per
 * iteration), and the threads step together:
 *   barrier                        everyone has read `changed` for this pass
 *   single:   changed = 0
 *   for + reduction(|:changed)     each thread sweeps its rows, OR-ing in changes
 *   single:   swap buffers, iters++
 * Each pass therefore costs four barriers (the explicit one plus the implicit
 * ones closing `single`, `for`, `single`) - this synchronisation is what
 * limits scaling when a pass has little work (see tools/omp_barrier.c).
 */
#include <string.h>
#include "grid.h"
#include "clock.h"
#include "terrain.h"
#include "omp_info.h"

int main(int argc, char **argv) {
    if (argc != 4) die("usage: flood_omp <input> <output> <depth_m>", NULL);
    Grid dem = grid_load(argv[1]);
    int R = dem.rows, C = dem.cols;
    size_t n = grid_cells(&dem);
    const float *z = dem.z;

    size_t seed = grid_argmin(&dem);
    float level = dem.z[seed] + (float)atof(argv[3]);

    Grid a = grid_new(R, C, dem.cellsize), b = grid_new(R, C, dem.cellsize);
    float *cur = a.z, *next = b.z;
    cur[seed] = next[seed] = 1.0f;

    int iters = 0, changed = 1;
    double t0 = now_ms();
    #pragma omp parallel
    while (changed) {
        #pragma omp barrier
        #pragma omp single
        changed = 0;

        #pragma omp for schedule(runtime) reduction(|:changed)
        for (int r = 1; r < R - 1; r++) {
            int mine = 0;
            for (int c = 1; c < C - 1; c++)
                next[r * C + c] = flood_cell(z, cur, C, r * C + c, level, &mine);
            changed |= mine;
        }

        #pragma omp single
        { float *t = cur; cur = next; next = t; iters++; }
    }
    double t1 = now_ms();

    size_t wet = 0;
    for (size_t i = 0; i < n; i++) wet += cur[i] != 0.0f;
    printf("RESULT workload=flood impl=openmp size=%dx%d workers=%d schedule=%s time_ms=%.3f iters=%d wet_cells=%zu\n",
           R, C, omp_get_max_threads(), omp_schedule_name(), t1 - t0, iters, wet);

    Grid out = { R, C, dem.cellsize, cur };
    grid_save(argv[2], &out);
    grid_free(&dem); grid_free(&a); grid_free(&b);
    return 0;
}
