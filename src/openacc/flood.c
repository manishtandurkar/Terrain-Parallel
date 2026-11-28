/* OpenACC flood fill - why data regions matter.
 * usage: flood_acc <input> <output> <depth_m> <resident|copy>
 *
 *   resident - one `data` region around the whole loop: the grids stay on
 *              the GPU and only the 4-byte `changed` flag returns per pass.
 *   copy     - no data region: every pass copies the terrain and both masks
 *              to the GPU and back, which is what a naive port does.
 * Same kernel, same answer; the difference is pure data movement.
 */
#include <string.h>
#include "grid.h"
#include "clock.h"
#include "terrain.h"

int main(int argc, char **argv) {
    if (argc != 5) die("usage: flood_acc <input> <output> <depth_m> <resident|copy>", NULL);
    Grid dem = grid_load(argv[1]);
    int R = dem.rows, C = dem.cols;
    size_t n = grid_cells(&dem);
    const float *z = dem.z;
    int resident = strcmp(argv[4], "resident") == 0;

    size_t seed = grid_argmin(&dem);
    float level = dem.z[seed] + (float)atof(argv[3]);

    Grid a = grid_new(R, C, dem.cellsize), b = grid_new(R, C, dem.cellsize);
    float *A = a.z, *B = b.z, *cur = A, *next = B;
    A[seed] = B[seed] = 1.0f;
    int iters = 0, changed = 1;

    double t0 = now_ms();
    if (resident) {
        #pragma acc data copyin(z[0:n]) copy(A[0:n], B[0:n])
        while (changed) {
            changed = 0;
            #pragma acc parallel loop collapse(2) reduction(|:changed) present(z[0:n], cur[0:n], next[0:n])
            for (int r = 1; r < R - 1; r++)
                for (int c = 1; c < C - 1; c++) {
                    int m = 0;
                    next[r * C + c] = flood_cell(z, cur, C, r * C + c, level, &m);
                    changed |= m;
                }
            float *t = cur; cur = next; next = t;
            iters++;
        }
    } else {
        while (changed) {
            changed = 0;
            #pragma acc parallel loop collapse(2) reduction(|:changed) copyin(z[0:n], cur[0:n]) copy(next[0:n])
            for (int r = 1; r < R - 1; r++)
                for (int c = 1; c < C - 1; c++) {
                    int m = 0;
                    next[r * C + c] = flood_cell(z, cur, C, r * C + c, level, &m);
                    changed |= m;
                }
            float *t = cur; cur = next; next = t;
            iters++;
        }
    }
    double t1 = now_ms();

    size_t wet = 0;
    for (size_t i = 0; i < n; i++) wet += cur[i] != 0.0f;
    printf("RESULT workload=flood impl=openacc size=%dx%d workers=gpu schedule=%s time_ms=%.3f iters=%d wet_cells=%zu\n",
           R, C, argv[4], t1 - t0, iters, wet);

    Grid out = { R, C, dem.cellsize, cur };
    grid_save(argv[2], &out);
    grid_free(&dem); grid_free(&a); grid_free(&b);
    return 0;
}
