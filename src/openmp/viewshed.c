/* OpenMP viewshed - load balancing on irregular work.
 * usage: OMP_NUM_THREADS=4 OMP_SCHEDULE=dynamic,4 viewshed_omp <input> <output> <peak|valley>
 *
 * Rows near the observer finish fast, distant rows with clear sight lines
 * take hundreds of steps per cell. With schedule(static) each thread gets one
 * fixed band of rows, so the thread with the "expensive" band decides the
 * run time. dynamic / guided hand out rows on demand and even this out.
 * Each thread's busy time is recorded to measure the imbalance directly.
 */
#include <string.h>
#include "grid.h"
#include "clock.h"
#include "terrain.h"
#include "omp_info.h"

int main(int argc, char **argv) {
    if (argc != 4) die("usage: viewshed_omp <input> <output> <peak|valley>", NULL);
    Grid dem = grid_load(argv[1]);
    Grid out = grid_new(dem.rows, dem.cols, dem.cellsize);
    int R = dem.rows, C = dem.cols;
    const float *z = dem.z;
    float *o = out.z;

    size_t obs = strcmp(argv[3], "peak") == 0 ? grid_argmax(&dem) : grid_argmin(&dem);
    int orow = (int)(obs / C), ocol = (int)(obs % C);
    float eye = dem.z[obs] + EYE_HEIGHT;

    int P = omp_get_max_threads();
    double *busy = (double *)calloc(P, sizeof(double));

    double t0 = now_ms();
    #pragma omp parallel
    {
        double b0 = now_ms();
        #pragma omp for schedule(runtime) nowait
        for (int r = 0; r < R; r++)
            for (int c = 0; c < C; c++)
                o[r * C + c] = viewshed_cell(z, C, orow, ocol, eye, r, c);
        busy[omp_get_thread_num()] = now_ms() - b0;
    }
    double t1 = now_ms();

    /* imbalance = slowest thread / average thread (1.00 = perfect) */
    double mx = 0, sum = 0;
    for (int i = 0; i < P; i++) { sum += busy[i]; if (busy[i] > mx) mx = busy[i]; }

    size_t seen = 0;
    for (size_t i = 0; i < grid_cells(&out); i++) seen += o[i] != 0.0f;
    printf("RESULT workload=viewshed impl=openmp size=%dx%d workers=%d schedule=%s observer=%s "
           "time_ms=%.3f visible_pct=%.2f imbalance=%.2f\n",
           R, C, P, omp_schedule_name(), argv[3], t1 - t0, 100.0 * seen / grid_cells(&out),
           mx / (sum / P));
    grid_save(argv[2], &out);
    free(busy); grid_free(&dem); grid_free(&out);
    return 0;
}
