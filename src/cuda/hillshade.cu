/* CUDA hillshade - global memory vs shared-memory tiling, and block size.
 * usage: hillshade_cuda <input> <output> <global|shared> <block>
 *   block = side of the square thread block (8, 16 or 32)
 *
 * global - each thread reads its 9 neighbours straight from global memory
 *          (neighbouring threads re-read the same values; the L1/L2 caches
 *          absorb some of this).
 * shared - each block first copies its tile plus a 1-cell halo into
 *          __shared__ memory, waits at __syncthreads(), then computes from
 *          the tile, so each input value is fetched from DRAM about once.
 * The cell size lives in __constant__ memory (same value for every thread,
 * broadcast through the constant cache).
 */
#include <cstring>
#include "grid.h"
#include "terrain.h"
#include "cuda_util.h"

#define REPS 20

__constant__ float c_cellsize;

__global__ void hs_global(const float *z, float *o, int R, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < 1 || c < 1 || r >= R - 1 || c >= C - 1) return;
    o[r * C + c] = hillshade_cell(z + r * C + c, C, c_cellsize);
}

__global__ void hs_shared(const float *z, float *o, int R, int C) {
    extern __shared__ float tile[];             /* (B+2) x (B+2) */
    int B = blockDim.x, T = B + 2;
    int r0 = blockIdx.y * B - 1, c0 = blockIdx.x * B - 1;   /* tile's top-left, incl. halo */

    for (int k = threadIdx.y * B + threadIdx.x; k < T * T; k += B * B) {
        int gr = min(max(r0 + k / T, 0), R - 1);
        int gc = min(max(c0 + k % T, 0), C - 1);
        tile[k] = z[gr * C + gc];
    }
    __syncthreads();

    int r = r0 + 1 + threadIdx.y, c = c0 + 1 + threadIdx.x;
    if (r < 1 || c < 1 || r >= R - 1 || c >= C - 1) return;
    o[r * C + c] = hillshade_cell(&tile[(threadIdx.y + 1) * T + threadIdx.x + 1], T, c_cellsize);
}

int main(int argc, char **argv) {
    if (argc != 5) die("usage: hillshade_cuda <input> <output> <global|shared> <block>", NULL);
    Grid dem = grid_load(argv[1]);
    Grid out = grid_new(dem.rows, dem.cols, dem.cellsize);
    int R = dem.rows, C = dem.cols, B = atoi(argv[4]);
    int shared = strcmp(argv[3], "shared") == 0;
    size_t bytes = grid_cells(&dem) * sizeof(float);

    float *dz, *dout;
    CUDA_CHECK(cudaMalloc(&dz, bytes));
    CUDA_CHECK(cudaMalloc(&dout, bytes));
    CUDA_CHECK(cudaMemset(dout, 0, bytes));
    CUDA_CHECK(cudaMemcpyToSymbol(c_cellsize, &dem.cellsize, sizeof(float)));

    dim3 block(B, B), grid((C + B - 1) / B, (R + B - 1) / B);
    size_t smem = shared ? (size_t)(B + 2) * (B + 2) * sizeof(float) : 0;

    cudaEvent_t e[5];
    for (int i = 0; i < 5; i++) CUDA_CHECK(cudaEventCreate(&e[i]));

    CUDA_CHECK(cudaEventRecord(e[0]));
    CUDA_CHECK(cudaMemcpy(dz, dem.z, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e[1]));

    if (shared) hs_shared<<<grid, block, smem>>>(dz, dout, R, C);     /* warm-up */
    else        hs_global<<<grid, block>>>(dz, dout, R, C);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(e[2]));
    for (int i = 0; i < REPS; i++) {
        if (shared) hs_shared<<<grid, block, smem>>>(dz, dout, R, C);
        else        hs_global<<<grid, block>>>(dz, dout, R, C);
    }
    CUDA_CHECK(cudaEventRecord(e[3]));
    CUDA_CHECK(cudaMemcpy(out.z, dout, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e[4]));

    float h2d = event_ms(e[0], e[1]), kern = event_ms(e[2], e[3]) / REPS, d2h = event_ms(e[3], e[4]);
    printf("RESULT workload=hillshade impl=cuda size=%dx%d workers=gpu variant=%s block=%d "
           "time_ms=%.4f h2d_ms=%.3f d2h_ms=%.3f total_ms=%.3f\n",
           R, C, argv[3], B, kern, h2d, d2h, h2d + kern + d2h);

    grid_save(argv[2], &out);
    cudaFree(dz); cudaFree(dout);
    grid_free(&dem); grid_free(&out);
    return 0;
}
