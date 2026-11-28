/* Serial viewshed.
 * usage: viewshed_serial <input> <output> <peak|valley>
 *   peak   - observer on the highest cell (long rays, much is visible)
 *   valley - observer on the lowest cell  (rays blocked almost at once)
 */
#include <string.h>
#include "grid.h"
#include "clock.h"
#include "terrain.h"

int main(int argc, char **argv) {
    if (argc != 4) die("usage: viewshed_serial <input> <output> <peak|valley>", NULL);
    Grid dem = grid_load(argv[1]);
    Grid out = grid_new(dem.rows, dem.cols, dem.cellsize);
    int R = dem.rows, C = dem.cols;

    size_t obs = strcmp(argv[3], "peak") == 0 ? grid_argmax(&dem) : grid_argmin(&dem);
    int orow = (int)(obs / C), ocol = (int)(obs % C);
    float eye = dem.z[obs] + EYE_HEIGHT;

    double t0 = now_ms();
    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++)
            out.z[r * C + c] = viewshed_cell(dem.z, C, orow, ocol, eye, r, c);
    double t1 = now_ms();

    size_t seen = 0;
    for (size_t i = 0; i < grid_cells(&out); i++) seen += out.z[i] != 0.0f;
    printf("RESULT workload=viewshed impl=serial size=%dx%d workers=1 observer=%s time_ms=%.3f visible_pct=%.2f\n",
           R, C, argv[3], t1 - t0, 100.0 * seen / grid_cells(&out));
    grid_save(argv[2], &out);
    grid_free(&dem); grid_free(&out);
    return 0;
}
