/* MPI viewshed - block vs cyclic distribution of irregular work.
 * usage: mpirun -np 4 viewshed_mpi <input> <output> <peak|valley> <block|cyclic>
 *
 * A ray can cross the whole grid, so every rank needs all of it: the grid
 * is broadcast once (MPI_Bcast). Rows are then shared out either
 *   block  - rank k takes one contiguous band of rows
 *   cyclic - rank k takes rows k, k+P, k+2P, ...
 * Cyclic spreads the expensive rows (far from the observer) over all ranks.
 * Each rank writes its rows into a zeroed full-size grid and the grids are
 * summed onto rank 0 (MPI_Reduce). Busy time per rank gives the imbalance.
 */
#include <string.h>
#include "grid.h"
#include "terrain.h"
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    if (argc != 5) die("usage: viewshed_mpi <input> <output> <peak|valley> <block|cyclic>", NULL);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    int cyclic = strcmp(argv[4], "cyclic") == 0;

    Grid dem = { 0, 0, 0, NULL };
    int hdr[4];   /* rows, cols, observer row, observer col */
    float h, eye;
    if (rank == 0) {
        dem = grid_load(argv[1]);
        size_t obs = strcmp(argv[3], "peak") == 0 ? grid_argmax(&dem) : grid_argmin(&dem);
        hdr[0] = dem.rows; hdr[1] = dem.cols;
        hdr[2] = (int)(obs / dem.cols); hdr[3] = (int)(obs % dem.cols);
        h = dem.cellsize; eye = dem.z[obs] + EYE_HEIGHT;
    }
    MPI_Bcast(hdr, 4, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&h, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&eye, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);
    int R = hdr[0], C = hdr[1];
    if (rank != 0) dem = grid_new(R, C, h);
    Grid part = grid_new(R, C, h);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    MPI_Bcast(dem.z, R * C, MPI_FLOAT, 0, MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    int start = cyclic ? rank : (int)((long long)rank * R / P);
    int stop  = cyclic ? R    : (int)((long long)(rank + 1) * R / P);
    int step  = cyclic ? P    : 1;
    for (int r = start; r < stop; r += step)
        for (int c = 0; c < C; c++)
            part.z[r * C + c] = viewshed_cell(dem.z, C, hdr[2], hdr[3], eye, r, c);
    double busy = MPI_Wtime() - t1, busy_max, busy_sum;

    MPI_Barrier(MPI_COMM_WORLD);
    double t2 = MPI_Wtime();
    Grid res = { R, C, h, NULL };
    if (rank == 0) res = grid_new(R, C, h);
    MPI_Reduce(part.z, res.z, R * C, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
    double t3 = MPI_Wtime();

    MPI_Reduce(&busy, &busy_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&busy, &busy_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        size_t seen = 0;
        for (size_t i = 0; i < grid_cells(&res); i++) seen += res.z[i] != 0.0f;
        printf("RESULT workload=viewshed impl=mpi size=%dx%d workers=%d schedule=%s observer=%s "
               "time_ms=%.3f bcast_ms=%.3f compute_ms=%.3f reduce_ms=%.3f visible_pct=%.2f imbalance=%.2f\n",
               R, C, P, argv[4], argv[3], (t3 - t0) * 1e3, (t1 - t0) * 1e3, (t2 - t1) * 1e3,
               (t3 - t2) * 1e3, 100.0 * seen / grid_cells(&res), busy_max / (busy_sum / P));
        grid_save(argv[2], &res);
        grid_free(&res);
    }
    grid_free(&dem); grid_free(&part);
    MPI_Finalize();
    return 0;
}
