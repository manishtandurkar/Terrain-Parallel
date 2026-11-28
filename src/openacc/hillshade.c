/* OpenACC hillshade - the serial loop plus directives.
 * usage: hillshade_acc <input> <output>
 *
 * A data region moves the grid to the GPU once; inside it, `parallel loop
 * collapse(2)` turns the two loops into one big grid of GPU threads.
 * Reported: kernel time, and total time including host<->device copies.
 */
#include "grid.h"
#include "clock.h"
#include "terrain.h"

int main(int argc, char **argv) {
    if (argc != 3) die("usage: hillshade_acc <input> <output>", NULL);
    Grid dem = grid_load(argv[1]);
    Grid out = grid_new(dem.rows, dem.cols, dem.cellsize);
    int R = dem.rows, C = dem.cols;
    size_t n = grid_cells(&dem);
    const float *z = dem.z;
    float *o = out.z, h = dem.cellsize;

    double t0 = now_ms(), k0, k1;
    #pragma acc data copyin(z[0:n]) copy(o[0:n])
    {
        k0 = now_ms();
        #pragma acc parallel loop collapse(2) present(z[0:n], o[0:n])
        for (int r = 1; r < R - 1; r++)
            for (int c = 1; c < C - 1; c++)
                o[r * C + c] = hillshade_cell(&z[r * C + c], C, h);
        k1 = now_ms();
    }
    double t1 = now_ms();

    printf("RESULT workload=hillshade impl=openacc size=%dx%d workers=gpu time_ms=%.3f total_ms=%.3f\n",
           R, C, k1 - k0, t1 - t0);
    grid_save(argv[2], &out);
    grid_free(&dem); grid_free(&out);
    return 0;
}
