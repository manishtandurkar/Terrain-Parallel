/* compare - check a parallel result against the serial reference, cell by cell.
 * usage: compare <reference> <candidate> [tolerance]
 * Prints: COMPARE cells=N mismatches=M max_diff=D PASS|FAIL   (exit 1 on FAIL)
 * A cell mismatches when |ref - cand| > tolerance (default 0 = bit-exact).
 */
#include <math.h>
#include "grid.h"

int main(int argc, char **argv) {
    if (argc < 3) die("usage: compare <reference> <candidate> [tolerance]", NULL);
    float tol = argc > 3 ? (float)atof(argv[3]) : 0.0f;
    Grid a = grid_load(argv[1]), b = grid_load(argv[2]);
    if (a.rows != b.rows || a.cols != b.cols) die("grids differ in size:", argv[2]);

    size_t bad = 0;
    double worst = 0;
    for (size_t i = 0; i < grid_cells(&a); i++) {
        double d = fabs((double)a.z[i] - b.z[i]);
        if (d > worst) worst = d;
        if (d > tol) bad++;
    }
    printf("COMPARE cells=%zu mismatches=%zu max_diff=%g %s\n",
           grid_cells(&a), bad, worst, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
