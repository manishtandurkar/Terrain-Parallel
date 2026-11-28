/* terrain.h - the per-cell computation of each workload, written once.
 *
 * Every implementation (serial, OpenMP, MPI, OpenACC, CUDA) calls these
 * functions, so the versions differ only in how the cells are divided among
 * workers. With CUDA the functions compile for both host and device, and
 * with OpenACC they are marked as device routines.
 */
#ifndef TERRAIN_H
#define TERRAIN_H

#include <math.h>
#include <stdlib.h>

#ifdef __CUDACC__
#define HD __host__ __device__ static inline
#else
#define HD static inline
#endif

/* ---------- 1. Hillshade: regular 3x3 stencil (Horn's method) ----------
 *   a b c
 *   d e f      dz/dx = ((c + 2f + i) - (a + 2d + g)) / 8h
 *   g h i      dz/dy = ((g + 2h + i) - (a + 2b + c)) / 8h
 * Brightness 0..255 for a sun at azimuth 315 deg, altitude 45 deg.
 * `p` points at the centre cell, `w` is the row stride.
 */
#define SUN_ZENITH  0.78539816f   /* 90 - 45 deg, in radians */
#define SUN_AZIMUTH 5.49778714f   /* 315 deg, in radians      */

#ifdef _OPENACC
#pragma acc routine seq     /* callable from OpenACC loops */
#endif
HD float hillshade_cell(const float *p, int w, float cellsize) {
    float a = p[-w - 1], b = p[-w], c = p[-w + 1];
    float d = p[-1],                f = p[1];
    float g = p[w - 1],  h = p[w],  i = p[w + 1];

    float dzdx = ((c + 2.0f * f + i) - (a + 2.0f * d + g)) / (8.0f * cellsize);
    float dzdy = ((g + 2.0f * h + i) - (a + 2.0f * b + c)) / (8.0f * cellsize);

    float slope  = atanf(sqrtf(dzdx * dzdx + dzdy * dzdy));
    float aspect = atan2f(dzdy, -dzdx);

    float v = 255.0f * (cosf(SUN_ZENITH) * cosf(slope) +
                        sinf(SUN_ZENITH) * sinf(slope) * cosf(SUN_AZIMUTH - aspect));
    return v < 0.0f ? 0.0f : v;
}

/* ---------- 2. Viewshed: irregular work (line-of-sight ray march) ----------
 * Is cell (r, c) visible from an observer at (or, oc) whose eye is at height
 * eye_z? Walk the straight line from the observer in n = max(|dr|, |dc|)
 * steps. Every sample lies on the same ray, so horizontal distance is
 * proportional to the step number t, and "angle" can be compared as
 * (height difference) / t. The ray stops as soon as the target is blocked,
 * so the work per cell varies from 1 step to hundreds: this is what makes
 * the workload irregular.
 * Integer stepping + one division per step gives bit-identical results on
 * CPU and GPU.
 */
#define EYE_HEIGHT 2.0f

#ifdef _OPENACC
#pragma acc routine seq     /* callable from OpenACC loops */
#endif
HD float viewshed_cell(const float *z, int cols, int or_, int oc, float eye_z, int r, int c) {
    int dr = r - or_, dc = c - oc;
    int n = abs(dr) > abs(dc) ? abs(dr) : abs(dc);
    if (n <= 1) return 1.0f;

    float target = (z[r * cols + c] - eye_z) / (float)n;
    for (int t = 1; t < n; t++) {
        /* nearest cell to the point t/n of the way along the ray */
        int sr = or_ + (2 * dr * t + (dr >= 0 ? n : -n)) / (2 * n);
        int sc = oc  + (2 * dc * t + (dc >= 0 ? n : -n)) / (2 * n);
        if ((z[sr * cols + sc] - eye_z) / (float)t >= target) return 0.0f;
    }
    return 1.0f;
}

/* ---------- 3. Flood fill: iterative propagation with a global test ----------
 * Water starts at the lowest cell and spreads to 4-neighbours whose ground
 * is at or below the water level. One Jacobi step reads `cur` and writes
 * `next`; the caller repeats until no cell changes. Because each step only
 * reads the previous state, the result and the iteration count are the same
 * however the cells are split up. Call it for interior cells only.
 * Returns the new value and sets *changed to 1 if the cell became wet.
 */
#ifdef _OPENACC
#pragma acc routine seq     /* callable from OpenACC loops */
#endif
HD float flood_cell(const float *z, const float *cur, int cols, int i, float level, int *changed) {
    if (cur[i] != 0.0f) return 1.0f;
    if (z[i] > level) return 0.0f;
    if (cur[i - 1] != 0.0f || cur[i + 1] != 0.0f ||
        cur[i - cols] != 0.0f || cur[i + cols] != 0.0f) {
        *changed = 1;
        return 1.0f;
    }
    return 0.0f;
}

#endif
