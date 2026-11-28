/* MPI flood fill - halo exchange and a global reduction every iteration.
 * usage: mpirun -np 4 flood_mpi <input> <output> <depth_m>
 *
 * Each rank owns a band of rows (plus ghost rows). Every pass:
 *   1. exchange the ghost rows of the water mask with both neighbours
 *   2. update the owned rows (one Jacobi step)
 *   3. MPI_Allreduce(MPI_LOR) of "did anything change?" so all ranks agree
 *      on whether to stop
 * Communication happens every pass, so with many cheap passes it dominates.
 * Reported: total time, and how much of the loop went to communication.
 */
#include "grid.h"
#include "terrain.h"
#include "mpi_rows.h"

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    if (argc != 4) die("usage: flood_mpi <input> <output> <depth_m>", NULL);

    int world;
    MPI_Comm_rank(MPI_COMM_WORLD, &world);
    Grid dem = { 0, 0, 0, NULL };
    int hdr[2];
    float hdrf[2];   /* cellsize, water level */
    long long seed = 0;
    if (world == 0) {
        dem = grid_load(argv[1]);
        seed = (long long)grid_argmin(&dem);
        hdr[0] = dem.rows; hdr[1] = dem.cols;
        hdrf[0] = dem.cellsize; hdrf[1] = dem.z[seed] + (float)atof(argv[3]);
    }
    MPI_Bcast(hdr, 2, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(hdrf, 2, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&seed, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    int R = hdr[0], C = hdr[1];
    float level = hdrf[1];

    RowSplit s = row_split(R, C);
    size_t ext_n = (size_t)(s.n + 2) * C;
    float *z = (float *)calloc(ext_n, sizeof(float));
    float *cur = (float *)calloc(ext_n, sizeof(float));
    float *next = (float *)calloc(ext_n, sizeof(float));

    MPI_Barrier(s.comm);
    double t0 = MPI_Wtime();
    MPI_Scatterv(dem.z, s.counts, s.displs, MPI_FLOAT, z + C, s.n * C, MPI_FLOAT, 0, s.comm);
    exchange_halos(z, &s, C);     /* terrain halos never change: once is enough */

    long long seed_row = seed / C;
    if (seed_row >= s.first && seed_row < s.first + s.n) {
        size_t i = (size_t)(seed_row - s.first + 1) * C + seed % C;
        cur[i] = next[i] = 1.0f;
    }

    int iters = 0, changed = 1;
    double comm = 0;
    while (changed) {
        double c0 = MPI_Wtime();
        exchange_halos(cur, &s, C);
        comm += MPI_Wtime() - c0;

        int mine = 0;
        for (int li = 0; li < s.n; li++) {
            int g = s.first + li;
            if (g == 0 || g == R - 1) continue;
            for (int c = 1; c < C - 1; c++) {
                size_t i = (size_t)(li + 1) * C + c;
                next[i] = flood_cell(z, cur, C, (int)i, level, &mine);
            }
        }

        c0 = MPI_Wtime();
        MPI_Allreduce(&mine, &changed, 1, MPI_INT, MPI_LOR, s.comm);
        comm += MPI_Wtime() - c0;
        float *t = cur; cur = next; next = t;
        iters++;
    }

    Grid res = { R, C, hdrf[0], NULL };
    if (s.rank == 0) res = grid_new(R, C, hdrf[0]);
    MPI_Gatherv(cur + C, s.n * C, MPI_FLOAT, res.z, s.counts, s.displs, MPI_FLOAT, 0, s.comm);
    double t1 = MPI_Wtime();

    double comm_max;
    MPI_Reduce(&comm, &comm_max, 1, MPI_DOUBLE, MPI_MAX, 0, s.comm);
    if (s.rank == 0) {
        size_t wet = 0;
        for (size_t i = 0; i < grid_cells(&res); i++) wet += res.z[i] != 0.0f;
        printf("RESULT workload=flood impl=mpi size=%dx%d workers=%d time_ms=%.3f comm_ms=%.3f iters=%d wet_cells=%zu\n",
               R, C, s.size, (t1 - t0) * 1e3, comm_max * 1e3, iters, wet);
        grid_save(argv[2], &res);
        grid_free(&res); grid_free(&dem);
    }
    free(z); free(cur); free(next);
    row_split_free(&s);
    MPI_Finalize();
    return 0;
}
