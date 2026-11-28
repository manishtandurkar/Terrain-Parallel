/* MPI hillshade - distributed memory, halo exchange overlapped with compute.
 * usage: mpirun -np 4 hillshade_mpi <input> <output>
 *
 * 1. Rank 0 reads the grid and scatters row blocks (MPI_Scatterv).
 * 2. The 3x3 stencil needs one row from each neighbour. Each rank starts a
 *    non-blocking halo exchange (MPI_Isend / MPI_Irecv), computes the rows
 *    that need no halo while the messages are in flight, then waits and
 *    finishes its first and last row.
 * 3. Rank 0 gathers the result (MPI_Gatherv).
 * Reported: total time and its scatter / compute / gather parts.
 */
#include "grid.h"
#include "terrain.h"
#include "mpi_rows.h"

static void do_row(const float *ext, float *out, int li, const RowSplit *s, int R, int C, float h) {
    int g = s->first + li;                 /* global row */
    if (g == 0 || g == R - 1) return;      /* image border stays 0 */
    const float *row = ext + (li + 1) * C;
    for (int c = 1; c < C - 1; c++) out[li * C + c] = hillshade_cell(row + c, C, h);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    if (argc != 3) die("usage: hillshade_mpi <input> <output>", NULL);

    int world;
    MPI_Comm_rank(MPI_COMM_WORLD, &world);
    Grid dem = { 0, 0, 0, NULL };
    int hdr[2];
    float h;
    if (world == 0) { dem = grid_load(argv[1]); hdr[0] = dem.rows; hdr[1] = dem.cols; h = dem.cellsize; }
    MPI_Bcast(hdr, 2, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&h, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);
    int R = hdr[0], C = hdr[1];

    RowSplit s = row_split(R, C);
    float *ext = (float *)calloc((size_t)(s.n + 2) * C, sizeof(float));
    float *out = (float *)calloc((size_t)s.n * C, sizeof(float));

    MPI_Barrier(s.comm);
    double t0 = MPI_Wtime();
    MPI_Scatterv(dem.z, s.counts, s.displs, MPI_FLOAT, ext + C, s.n * C, MPI_FLOAT, 0, s.comm);
    double t1 = MPI_Wtime();

    MPI_Request req[4];
    MPI_Irecv(ext,                C, MPI_FLOAT, s.up,   0, s.comm, &req[0]);
    MPI_Irecv(ext + (s.n + 1) * C, C, MPI_FLOAT, s.down, 1, s.comm, &req[1]);
    MPI_Isend(ext + C,            C, MPI_FLOAT, s.up,   1, s.comm, &req[2]);
    MPI_Isend(ext + s.n * C,      C, MPI_FLOAT, s.down, 0, s.comm, &req[3]);

    for (int li = 1; li < s.n - 1; li++) do_row(ext, out, li, &s, R, C, h);   /* no halo needed */
    MPI_Waitall(4, req, MPI_STATUSES_IGNORE);
    do_row(ext, out, 0, &s, R, C, h);
    if (s.n > 1) do_row(ext, out, s.n - 1, &s, R, C, h);

    MPI_Barrier(s.comm);
    double t2 = MPI_Wtime();
    Grid res = { R, C, h, NULL };
    if (s.rank == 0) res = grid_new(R, C, h);
    MPI_Gatherv(out, s.n * C, MPI_FLOAT, res.z, s.counts, s.displs, MPI_FLOAT, 0, s.comm);
    double t3 = MPI_Wtime();

    if (s.rank == 0) {
        printf("RESULT workload=hillshade impl=mpi size=%dx%d workers=%d time_ms=%.3f "
               "scatter_ms=%.3f compute_ms=%.3f gather_ms=%.3f\n",
               R, C, s.size, (t3 - t0) * 1e3, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3);
        grid_save(argv[2], &res);
        grid_free(&res); grid_free(&dem);
    }
    free(ext); free(out);
    row_split_free(&s);
    MPI_Finalize();
    return 0;
}
