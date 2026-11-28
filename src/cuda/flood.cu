/* CUDA flood fill - one kernel launch per pass, atomic convergence flag.
 * usage: flood_cuda <input> <output> <depth_m>
 *
 * Both masks stay in device memory for the whole run. Each pass:
 *   cudaMemset(flag, 0) -> kernel (a thread that floods a cell does
 *   atomicOr(flag, 1)) -> copy the 4-byte flag back to decide whether to stop.
 * So the per-pass cost is a launch + a tiny transfer + an implicit
 * device-wide synchronisation; the grids cross PCIe only at start and end.
 */
#include "grid.h"
#include "terrain.h"
#include "cuda_util.h"

__global__ void flood_step(const float *z, const float *cur, float *next, int R, int C,
                           float level, int *flag) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < 1 || c < 1 || r >= R - 1 || c >= C - 1) return;
    int m = 0;
    next[r * C + c] = flood_cell(z, cur, C, r * C + c, level, &m);
    if (m) atomicOr(flag, 1);
}

int main(int argc, char **argv) {
    if (argc != 4) die("usage: flood_cuda <input> <output> <depth_m>", NULL);
    Grid dem = grid_load(argv[1]);
    int R = dem.rows, C = dem.cols;
    size_t n = grid_cells(&dem), bytes = n * sizeof(float);

    size_t seed = grid_argmin(&dem);
    float level = dem.z[seed] + (float)atof(argv[3]);
    Grid out = grid_new(R, C, dem.cellsize);
    out.z[seed] = 1.0f;

    float *dz, *cur, *next;
    int *dflag;
    CUDA_CHECK(cudaMalloc(&dz, bytes));
    CUDA_CHECK(cudaMalloc(&cur, bytes));
    CUDA_CHECK(cudaMalloc(&next, bytes));
    CUDA_CHECK(cudaMalloc(&dflag, sizeof(int)));
    dim3 block(16, 16), grid((C + 15) / 16, (R + 15) / 16);

    cudaEvent_t e[4];
    for (int i = 0; i < 4; i++) CUDA_CHECK(cudaEventCreate(&e[i]));
    CUDA_CHECK(cudaEventRecord(e[0]));
    CUDA_CHECK(cudaMemcpy(dz, dem.z, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cur, out.z, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(next, out.z, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e[1]));

    int iters = 0, flag = 1;
    while (flag) {
        CUDA_CHECK(cudaMemset(dflag, 0, sizeof(int)));
        flood_step<<<grid, block>>>(dz, cur, next, R, C, level, dflag);
        CUDA_CHECK(cudaMemcpy(&flag, dflag, sizeof(int), cudaMemcpyDeviceToHost));
        float *t = cur; cur = next; next = t;
        iters++;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e[2]));
    CUDA_CHECK(cudaMemcpy(out.z, cur, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e[3]));

    float h2d = event_ms(e[0], e[1]), loop = event_ms(e[1], e[2]), d2h = event_ms(e[2], e[3]);
    size_t wet = 0;
    for (size_t i = 0; i < n; i++) wet += out.z[i] != 0.0f;
    printf("RESULT workload=flood impl=cuda size=%dx%d workers=gpu time_ms=%.3f h2d_ms=%.3f d2h_ms=%.3f "
           "total_ms=%.3f iters=%d wet_cells=%zu\n",
           R, C, loop, h2d, d2h, h2d + loop + d2h, iters, wet);

    grid_save(argv[2], &out);
    cudaFree(dz); cudaFree(cur); cudaFree(next); cudaFree(dflag);
    grid_free(&dem); grid_free(&out);
    return 0;
}
