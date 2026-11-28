/* mpi_rows.h - 1D row-block decomposition shared by the MPI programs.
 *
 * Process k owns rows [first(k), first(k+1)). Each process keeps its rows in
 * an "extended" buffer with one ghost (halo) row above and below:
 *
 *   ext[0 .. C)            halo row from the process above
 *   ext[C .. (n+1)C)       the n owned rows
 *   ext[(n+1)C .. (n+2)C)  halo row from the process below
 *
 * Neighbours come from a 1D Cartesian topology; the first and last process
 * get MPI_PROC_NULL, so the same exchange code works at the edges.
 */
#ifndef MPI_ROWS_H
#define MPI_ROWS_H

#include <mpi.h>
#include <stdlib.h>

typedef struct {
    int rank, size;
    int up, down;        /* neighbour ranks or MPI_PROC_NULL */
    MPI_Comm comm;       /* 1D Cartesian communicator */
    int first, n;        /* first owned global row, number of owned rows */
    int *counts, *displs; /* per process, in floats, for Scatterv / Gatherv */
} RowSplit;

static inline int split_first(int R, int P, int k) { return (int)((long long)k * R / P); }

static inline RowSplit row_split(int R, int C) {
    RowSplit s;
    int dims[1] = { 0 }, periods[1] = { 0 };
    MPI_Comm_size(MPI_COMM_WORLD, &s.size);
    dims[0] = s.size;
    MPI_Cart_create(MPI_COMM_WORLD, 1, dims, periods, 0, &s.comm);
    MPI_Comm_rank(s.comm, &s.rank);
    MPI_Cart_shift(s.comm, 0, 1, &s.up, &s.down);

    s.counts = (int *)malloc(s.size * sizeof(int));
    s.displs = (int *)malloc(s.size * sizeof(int));
    for (int k = 0; k < s.size; k++) {
        int f = split_first(R, s.size, k);
        s.counts[k] = (split_first(R, s.size, k + 1) - f) * C;
        s.displs[k] = f * C;
    }
    s.first = split_first(R, s.size, s.rank);
    s.n = split_first(R, s.size, s.rank + 1) - s.first;
    return s;
}

/* Blocking halo exchange: send my first row up / last row down, receive the
 * neighbours' rows into my ghost rows. */
static inline void exchange_halos(float *ext, const RowSplit *s, int C) {
    MPI_Sendrecv(ext + C,            C, MPI_FLOAT, s->up,   0,
                 ext + (s->n + 1) * C, C, MPI_FLOAT, s->down, 0, s->comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(ext + s->n * C,     C, MPI_FLOAT, s->down, 1,
                 ext,                C, MPI_FLOAT, s->up,   1, s->comm, MPI_STATUS_IGNORE);
}

static inline void row_split_free(RowSplit *s) {
    free(s->counts); free(s->displs);
    MPI_Comm_free(&s->comm);
}

#endif
