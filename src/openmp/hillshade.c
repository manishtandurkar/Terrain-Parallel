/* OpenMP hillshade - shared-memory data parallelism on a regular stencil.
 * usage: OMP_NUM_THREADS=4 OMP_SCHEDULE=static hillshade_omp <input> <output>
 *
 * Rows are independent (each reads 3 input rows, writes 1 output row), so a
 * single work-sharing loop is enough. No synchronisation inside the loop.
 */
#include "grid.h"
#include "clock.h"
#include "terrain.h"
#include "omp_info.h"

int main(int argc, char **argv) {
    if (argc != 3) die("usage: hillshade_omp <input> <output>", NULL);
    Grid dem = grid_load(argv[1]);
    Grid out = grid_new(dem.rows, dem.cols, dem.cellsize);
    int R = dem.rows, C = dem.cols;
    const float *z = dem.z;
    float *o = out.z, h = dem.cellsize;

    double t0 = now_ms();
    #pragma omp parallel for schedule(runtime)
    for (int r = 1; r < R - 1; r++)
        for (int c = 1; c < C - 1; c++)
            o[r * C + c] = hillshade_cell(&z[r * C + c], C, h);
    double t1 = now_ms();

    printf("RESULT workload=hillshade impl=openmp size=%dx%d workers=%d schedule=%s time_ms=%.3f\n",
           R, C, omp_get_max_threads(), omp_schedule_name(), t1 - t0);
    grid_save(argv[2], &out);
    grid_free(&dem); grid_free(&out);
    return 0;
}
