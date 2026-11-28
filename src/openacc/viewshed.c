/* OpenACC viewshed.
 * usage: viewshed_acc <input> <output> <peak|valley>
 */
#include <string.h>
#include "grid.h"
#include "clock.h"
#include "terrain.h"

int main(int argc, char **argv) {
    if (argc != 4) die("usage: viewshed_acc <input> <output> <peak|valley>", NULL);
    Grid dem = grid_load(argv[1]);
    Grid out = grid_new(dem.rows, dem.cols, dem.cellsize);
    int R = dem.rows, C = dem.cols;
    size_t n = grid_cells(&dem);
    const float *z = dem.z;
    float *o = out.z;

    size_t obs = strcmp(argv[3], "peak") == 0 ? grid_argmax(&dem) : grid_argmin(&dem);
    int orow = (int)(obs / C), ocol = (int)(obs % C);
    float eye = dem.z[obs] + EYE_HEIGHT;

    double t0 = now_ms(), k0, k1;
    #pragma acc data copyin(z[0:n]) copyout(o[0:n])
    {
        k0 = now_ms();
        #pragma acc parallel loop collapse(2) present(z[0:n], o[0:n])
        for (int r = 0; r < R; r++)
            for (int c = 0; c < C; c++)
                o[r * C + c] = viewshed_cell(z, C, orow, ocol, eye, r, c);
        k1 = now_ms();
    }
    double t1 = now_ms();

    size_t seen = 0;
    for (size_t i = 0; i < n; i++) seen += o[i] != 0.0f;
    printf("RESULT workload=viewshed impl=openacc size=%dx%d workers=gpu observer=%s time_ms=%.3f total_ms=%.3f visible_pct=%.2f\n",
           R, C, argv[3], k1 - k0, t1 - t0, 100.0 * seen / n);
    grid_save(argv[2], &out);
    grid_free(&dem); grid_free(&out);
    return 0;
}
