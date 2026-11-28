/* grid.h - a 2D float32 raster and its file format.
 *
 * A grid "name" refers to two files:
 *   name.meta  text header:  rows=R  cols=C  cellsize=S   (one per line)
 *   name.bin   R*C little-endian float32 values, row-major
 */
#ifndef GRID_H
#define GRID_H

#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int rows, cols;
    float cellsize;     /* metres per cell */
    float *z;           /* rows*cols values, z[r*cols + c] */
} Grid;

static inline size_t grid_cells(const Grid *g) { return (size_t)g->rows * g->cols; }

static inline void die(const char *msg, const char *arg) {
    fprintf(stderr, "error: %s %s\n", msg, arg ? arg : "");
    exit(1);
}

static inline Grid grid_new(int rows, int cols, float cellsize) {
    Grid g = { rows, cols, cellsize, (float *)calloc((size_t)rows * cols, sizeof(float)) };
    if (!g.z) die("out of memory", NULL);
    return g;
}

static inline Grid grid_load(const char *name) {
    char path[1024];
    Grid g = { 0, 0, 30.0f, NULL };

    snprintf(path, sizeof path, "%s.meta", name);
    FILE *f = fopen(path, "r");
    if (!f) die("cannot open", path);
    char line[128];
    while (fgets(line, sizeof line, f)) {
        sscanf(line, "rows=%d", &g.rows);
        sscanf(line, "cols=%d", &g.cols);
        sscanf(line, "cellsize=%f", &g.cellsize);
    }
    fclose(f);
    if (g.rows < 3 || g.cols < 3) die("bad header in", path);

    Grid out = grid_new(g.rows, g.cols, g.cellsize);
    snprintf(path, sizeof path, "%s.bin", name);
    f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    if (fread(out.z, sizeof(float), grid_cells(&out), f) != grid_cells(&out)) die("short read", path);
    fclose(f);
    return out;
}

static inline void grid_save(const char *name, const Grid *g) {
    char path[1024];
    snprintf(path, sizeof path, "%s.meta", name);
    FILE *f = fopen(path, "w");
    if (!f) die("cannot write", path);
    fprintf(f, "rows=%d\ncols=%d\ncellsize=%.2f\n", g->rows, g->cols, g->cellsize);
    fclose(f);

    snprintf(path, sizeof path, "%s.bin", name);
    f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    fwrite(g->z, sizeof(float), grid_cells(g), f);
    fclose(f);
}

static inline void grid_free(Grid *g) { free(g->z); g->z = NULL; }

/* Index of the lowest / highest cell (first one on ties). */
static inline size_t grid_argmin(const Grid *g) {
    size_t best = 0;
    for (size_t i = 1; i < grid_cells(g); i++) if (g->z[i] < g->z[best]) best = i;
    return best;
}
static inline size_t grid_argmax(const Grid *g) {
    size_t best = 0;
    for (size_t i = 1; i < grid_cells(g); i++) if (g->z[i] > g->z[best]) best = i;
    return best;
}

#endif
