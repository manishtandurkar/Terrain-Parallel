/* CUDA viewshed - warp divergence.
 * usage: viewshed_cuda <input> <output> <peak|valley>
 *
 * One thread per cell. The 32 threads of a warp run in lock-step, so a warp
 * takes as long as its longest ray: where neighbouring cells stop after very
 * different numbers of steps, most lanes sit idle. Comparing the peak
 * observer (long, uneven rays) with the valley observer (rays blocked almost
 * at once) shows the cost.
 */
#include <cstring>
#include "grid.h"
#include "terrain.h"
#include "cuda_util.h"

#define REPS 5

__global__ void vs_kernel(const float *z, float *o, int R, int C, int orow, int ocol, float eye) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= R || c >= C) return;
    o[r * C + c] = viewshed_cell(z, C, orow, ocol, eye, r, c);
}

int main(int argc, char **argv) {
    if (argc != 4) die("usage: viewshed_cuda <input> <output> <peak|valley>", NULL);
    Grid dem = grid_load(argv[1]);
    Grid out = grid_new(dem.rows, dem.cols, dem.cellsize);
    int R = dem.rows, C = dem.cols;
    size_t bytes = grid_cells(&dem) * sizeof(float);

    size_t obs = strcmp(argv[3], "peak") == 0 ? grid_argmax(&dem) : grid_argmin(&dem);
    int orow = (int)(obs / C), ocol = (int)(obs % C);
    float eye = dem.z[obs] + EYE_HEIGHT;

    float *dz, *dout;
    CUDA_CHECK(cudaMalloc(&dz, bytes));
    CUDA_CHECK(cudaMalloc(&dout, bytes));
    dim3 block(16, 16), grid((C + 15) / 16, (R + 15) / 16);

    cudaEvent_t e[5];
    for (int i = 0; i < 5; i++) CUDA_CHECK(cudaEventCreate(&e[i]));
    CUDA_CHECK(cudaEventRecord(e[0]));
    CUDA_CHECK(cudaMemcpy(dz, dem.z, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e[1]));
    vs_kernel<<<grid, block>>>(dz, dout, R, C, orow, ocol, eye);       /* warm-up */
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e[2]));
    for (int i = 0; i < REPS; i++) vs_kernel<<<grid, block>>>(dz, dout, R, C, orow, ocol, eye);
    CUDA_CHECK(cudaEventRecord(e[3]));
    CUDA_CHECK(cudaMemcpy(out.z, dout, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e[4]));

    float h2d = event_ms(e[0], e[1]), kern = event_ms(e[2], e[3]) / REPS, d2h = event_ms(e[3], e[4]);
    size_t seen = 0;
    for (size_t i = 0; i < grid_cells(&out); i++) seen += out.z[i] != 0.0f;
    printf("RESULT workload=viewshed impl=cuda size=%dx%d workers=gpu observer=%s "
           "time_ms=%.4f h2d_ms=%.3f d2h_ms=%.3f total_ms=%.3f visible_pct=%.2f\n",
           R, C, argv[3], kern, h2d, d2h, h2d + kern + d2h, 100.0 * seen / grid_cells(&out));

    grid_save(argv[2], &out);
    cudaFree(dz); cudaFree(dout);
    grid_free(&dem); grid_free(&out);
    return 0;
}
