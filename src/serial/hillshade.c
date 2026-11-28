/* Serial hillshade - the baseline every parallel version is checked against.
 * usage: hillshade_serial <input> <output>
 */
#include "grid.h"
#include "clock.h"
#include "terrain.h"

int main(int argc, char **argv) {
    if (argc != 3) die("usage: hillshade_serial <input> <output>", NULL);
    Grid dem = grid_load(argv[1]);
    Grid out = grid_new(dem.rows, dem.cols, dem.cellsize);   /* border stays 0 */
    int R = dem.rows, C = dem.cols;

    double t0 = now_ms();
    for (int r = 1; r < R - 1; r++)
        for (int c = 1; c < C - 1; c++)
            out.z[r * C + c] = hillshade_cell(&dem.z[r * C + c], C, dem.cellsize);
    double t1 = now_ms();

    printf("RESULT workload=hillshade impl=serial size=%dx%d workers=1 time_ms=%.3f\n", R, C, t1 - t0);
    grid_save(argv[2], &out);
    grid_free(&dem); grid_free(&out);
    return 0;
}
