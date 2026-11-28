/* Serial flood fill.
 * usage: flood_serial <input> <output> <depth_m>
 * Water rises <depth_m> metres above the lowest cell and spreads from there.
 */
#include <string.h>
#include "grid.h"
#include "clock.h"
#include "terrain.h"

int main(int argc, char **argv) {
    if (argc != 4) die("usage: flood_serial <input> <output> <depth_m>", NULL);
    Grid dem = grid_load(argv[1]);
    int R = dem.rows, C = dem.cols;
    size_t n = grid_cells(&dem);

    size_t seed = grid_argmin(&dem);
    float level = dem.z[seed] + (float)atof(argv[3]);

    Grid a = grid_new(R, C, dem.cellsize), b = grid_new(R, C, dem.cellsize);
    float *cur = a.z, *next = b.z;
    cur[seed] = next[seed] = 1.0f;

    double t0 = now_ms();
    int iters = 0, changed = 1;
    while (changed) {
        changed = 0;
        for (int r = 1; r < R - 1; r++)
            for (int c = 1; c < C - 1; c++)
                next[r * C + c] = flood_cell(dem.z, cur, C, r * C + c, level, &changed);
        float *t = cur; cur = next; next = t;
        iters++;
    }
    double t1 = now_ms();

    size_t wet = 0;
    for (size_t i = 0; i < n; i++) wet += cur[i] != 0.0f;
    printf("RESULT workload=flood impl=serial size=%dx%d workers=1 time_ms=%.3f iters=%d wet_cells=%zu\n",
           R, C, t1 - t0, iters, wet);

    Grid out = { R, C, dem.cellsize, cur };
    grid_save(argv[2], &out);
    grid_free(&dem); grid_free(&a); grid_free(&b);
    return 0;
}
