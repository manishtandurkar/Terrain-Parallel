# Parallelising Terrain Analysis on Multicore CPUs, Message Passing and GPUs

CS372IA Parallel Architecture and GPU Programming, course project report.

## 1. Aim

Research question: for three grid computations with different parallel structure, how much
speedup do shared memory (OpenMP), message passing (MPI) and GPU offload (CUDA, OpenACC) give,
and what limits each one?

The input is a real digital elevation model (Copernicus GLO-30, Kodagu district, 30 m cells) at
three sizes: 512x512 (0.26 M cells), 1024x1024 (1.05 M) and 2048x2048 (4.19 M).

## 2. Workloads

| Workload | Parallel structure | Work per cell |
|---|---|---|
| Hillshade | regular 3x3 stencil, cells independent | constant (~40 flops + 6 transcendental calls) |
| Viewshed | independent cells, irregular cost | 1 to 2047 ray steps, stops at first obstruction |
| Flood fill | iterative, every pass depends on the previous one | constant per pass, but 124 to 1412 passes |

Hillshade (Horn's method). The slope and aspect of each cell come from its 8 neighbours:
dz/dx = ((c + 2f + i) - (a + 2d + g)) / 8h and dz/dy = ((g + 2h + i) - (a + 2b + c)) / 8h,
and brightness = 255 (cos Zs cos S + sin Zs sin S cos(As - A)) for a sun at azimuth 315 deg,
altitude 45 deg.

Viewshed. An observer stands 2 m above the highest cell ("peak") or the lowest cell ("valley").
A cell is visible if no cell on the straight line to it rises above the sight line. The ray
from the observer to a cell n steps away is sampled at t = 1 .. n-1; since every sample lies on
the same ray, the elevation angle can be compared as (z_t - z_eye) / t. The march stops at the
first blocking cell, so cost per cell varies by three orders of magnitude.

Flood fill. Water starts at the lowest cell; the level is 30 m above it. In each pass a dry cell
becomes wet if its ground is below the water level and one of its 4 neighbours is wet. Each
pass reads the previous mask and writes a new one (Jacobi style, double-buffered), so the answer
and the number of passes are the same however the work is divided. The run ends when a pass
changes nothing, which needs a global "did anything change?" decision every pass.

## 3. Implementations

The per-cell function for each workload is written once (`common/terrain.h`) and called by
every version, so the versions differ only in how cells are assigned to workers and how workers
communicate.

### 3.1 OpenMP (shared memory)
- Hillshade: `#pragma omp parallel for` over rows. No synchronisation inside the loop.
- Viewshed: `schedule(runtime)`, so the same binary is run with `OMP_SCHEDULE` = static,
  dynamic,1 and guided. Each thread records its busy time; imbalance = slowest / mean.
- Flood: one parallel region for the whole run. Each pass: `barrier`, `single` (reset flag),
  `for reduction(|:changed)`, `single` (swap buffers). That is four barriers per pass.

### 3.2 MPI (distributed memory)
- Common: 1D Cartesian communicator (`MPI_Cart_create`, `MPI_Cart_shift`); each rank owns a
  band of rows plus one ghost row above and below; edge ranks get `MPI_PROC_NULL` neighbours.
- Hillshade: `MPI_Scatterv` of row bands; non-blocking `MPI_Isend`/`MPI_Irecv` of ghost rows,
  computing the rows that do not need them while the messages travel, then `MPI_Waitall` and
  the two edge rows; `MPI_Gatherv` of the result.
- Viewshed: a ray can cross the whole grid, so the grid is broadcast (`MPI_Bcast`). Rows are
  assigned either in contiguous blocks or cyclically (row r to rank r mod p). Results are
  combined with `MPI_Reduce(SUM)`; busy times with `MPI_Reduce(MAX / SUM)`.
- Flood: ghost-row exchange (`MPI_Sendrecv`) and `MPI_Allreduce(LOR)` every pass.

### 3.3 CUDA
- Hillshade: (a) global memory, each thread reads its 9 inputs from DRAM / cache; (b) shared
  memory, each block loads a (B+2)^2 tile with halo, `__syncthreads()`, then computes from the
  tile. Cell size in `__constant__` memory. Block sizes 8x8, 16x16, 32x32.
- Viewshed: one thread per cell. Warps whose threads have very different ray lengths diverge.
- Flood: both masks stay on the device; per pass a kernel launch, `atomicOr` on a device flag,
  and a 4-byte copy back to decide whether to stop.
- Timing with CUDA events, separately for host-to-device copy, kernel and device-to-host copy.

### 3.4 OpenACC
- Hillshade and viewshed: `#pragma acc data` + `parallel loop collapse(2)`; the per-cell
  functions are `acc routine seq`.
- Flood: "resident" (one data region around the whole loop) vs "copy" (no data region, so every
  pass moves the terrain and both masks over PCIe). Same kernel, the difference is data movement.

## 4. Experimental setup

| | CPU experiments |
|---|---|
| Machine | Apple M5, 10 cores: 4 performance + 6 efficiency, 16 GB, macOS 27.2 |
| Compiler | GCC 16.2.0, `-O3`, the same compiler for serial, OpenMP and MPI |
| MPI | Open MPI 5.0.11 (all ranks on the one machine, shared-memory transport) |
| Method | each configuration run 5 times, fastest kept; p = 1, 2, 4, 6, 8, 10 |

The GPU experiments run in `colab/gpu_runs.ipynb` (see section 7).

Timing covers computation only (not file I/O). For MPI it includes distribution and collection
of the data (scatter / broadcast, gather / reduce), since that is a real cost of distributed
memory.

Note on the hardware: with 4 performance and 6 efficiency cores, the 5th to 10th workers run on
slower cores. macOS does not allow pinning threads to cores, which is why the fastest of 5 runs
is reported.

## 5. Verification

Every parallel output grid is compared cell by cell with the serial output (`tools/compare.c`).
All 162 CPU runs (3 sizes x 6 worker counts x 9 versions) matched the serial result exactly
(maximum difference 0). For the GPU, hillshade is allowed a difference of 0.05 out of 255
because the GPU's `atanf`/`cosf` round differently; viewshed and flood use only comparisons,
subtraction and IEEE division and must match exactly.

## 6. CPU results

Full tables: `results/summary.md`. Graphs: `results/graphs/1..4_*.png`.

### 6.1 Best speedup over serial

| Workload (2048x2048) | Serial (ms) | OpenMP | MPI |
|---|---|---|---|
| Hillshade | 73.4 | 4.29x (p=10, static) | 3.07x (p=8) |
| Viewshed, peak | 2303 | 3.73x (p=10, dynamic) | 3.23x (p=8, cyclic) |
| Flood | 2324 | 2.72x (p=6) | 2.97x (p=8) |

![strong scaling](../results/graphs/1_strong_scaling.png)

### 6.2 Hillshade: regular work, limited by cores and memory

OpenMP reaches 3.59x at p=4 (efficiency 90%), then flattens: 3.61x at 6 and 4.29x at 10. Up to 4
threads run on the performance cores; threads 5 to 10 add slower efficiency cores, and the whole
computation takes only 18 to 20 ms, so the fixed cost of starting the threads matters.

MPI is slower than OpenMP at every p. At p=8 on the 2048 grid the total of 23.9 ms splits into
3.8 ms scatter, 15.5 ms compute + halo, 4.5 ms gather: 35% of the time is spent moving the grid
between processes, which shared memory avoids. On the 512 grid MPI gains nothing (the Amdahl fit
gives f >= 1): computing takes 1.4 ms at p=8 but gathering the result takes 5.7 ms.

![MPI communication](../results/graphs/4_mpi_communication.png)

### 6.3 Viewshed: irregular work, limited by load balance

From the peak, rows far from the observer have long clear sight lines and rows near it are cheap,
so the cost is spread unevenly across the grid.

| p | static imbalance | dynamic imbalance | static (ms) | dynamic (ms) |
|---|---|---|---|---|
| 4 | 1.15 | 1.00 | 814.8 | 727.5 |
| 8 | 1.21 | 1.00 | 724.6 | 635.1 |
| 10 | 1.19 | 1.00 | 676.8 | 617.9 |

With `schedule(static)` each thread gets one fixed band of rows; the busiest thread does 15-21%
more than average, and everyone waits for it. `dynamic,1` hands out one row at a time and keeps
imbalance at 1.00, so it is the fastest schedule at every p (3.73x vs 3.40x at p=10). Dynamic also
adapts to the hardware: a thread on a slow efficiency core simply takes fewer rows. `guided` starts
with large chunks, so its first chunks contain the same expensive bands, and it behaves like static.

MPI shows the same effect with data distribution instead of scheduling: block rows give
imbalance 1.35 at p=8, cyclic rows 1.03, and cyclic is faster at every p > 1 (3.23x vs 2.59x at
p=8).

![viewshed load balance](../results/graphs/3_viewshed_load_balance.png)

The valley observer is a contrast: almost every ray is blocked within a few steps (0.15% of the
2048 grid is visible), so the serial run takes 64 ms instead of 2303 ms.

### 6.4 Flood fill: many passes, limited by synchronisation

The 2048 flood needs 1412 passes, each with about 1.6 ms of serial work. Each pass ends with a
global decision, so its cost is: work / p + synchronisation.

The barrier cost on this machine was measured directly (`tools/omp_barrier.c`): 6 us at 2 threads,
13 us at 4, 32 us at 8, because a barrier waits for the slowest core. OpenMP flood has four
barriers per pass, about 130 us at p=8. For the 2048 grid that is small next to 1.6 ms / 8 =
0.2 ms of work per pass, and OpenMP reaches 2.72x. For the 512 grid a pass is only 0.11 ms of
work in total, so at p=8 the barriers cost more than the computation and OpenMP becomes slower
than serial (0.66x at p=10).

MPI pays for a halo exchange and an `MPI_Allreduce` every pass: on the 2048 grid this is 205 ms
of 1447 ms at p=2 and 355 ms of 997 ms at p=10 (36%). Beyond p=8 the communication grows faster
than the compute shrinks, and the run gets slower.

### 6.5 Effect of problem size

![problem size](../results/graphs/2_problem_size.png)

Larger grids give each worker more work between synchronisation points. MPI hillshade improves
from no speedup (512) to 3.07x (2048), and OpenMP flood from 1.29x to 2.72x: Gustafson's
observation that parallel efficiency is recovered by growing the problem.

### 6.6 Amdahl and Karp-Flatt

Fitting Amdahl's law 1/S = f + (1 - f)/p to the 2048 measurements gives f = 0.11 for OpenMP
hillshade, 0.15 for dynamic viewshed and 0.26 for OpenMP flood. None of these programs has a
serial part that large: the code inside the timed region is entirely parallel. The Karp-Flatt
metric e(p) shows why: e generally grows with p (OpenMP flood: 0.16 at p=2, 0.20 at 4, 0.29 at
8, 0.33 at 10; OpenMP hillshade: 0.00 at 2, 0.04 at 4, 0.15 at 10). An e that is constant would mean a fixed serial fraction; an e that rises
with p means the loss is parallel overhead that increases with the number of workers, which here
is synchronisation, communication, load imbalance and the slower efficiency cores.

## 7. GPU results

Run `colab/gpu_runs.ipynb`. It builds the CUDA and OpenACC versions, runs
`scripts/bench.py gpu` (including the serial versions on the same machine as the reference),
checks every output, and produces `results/csv/gpu.csv`, `results/graphs/5_cuda_block_size.png`,
`results/graphs/6_gpu_transfers.png` and the GPU table in `results/summary.md`.

What the GPU experiments measure:
- Hillshade: global vs shared-memory kernel at block sizes 8, 16, 32; kernel time vs time
  including PCIe copies.
- Viewshed: peak vs valley observer, the cost of warp divergence.
- Flood: per-pass kernel launch + 4-byte flag copy (CUDA); resident vs copy data regions (OpenACC).

(Results to be added after the Colab run.)

## 8. Conclusions

1. Regular, independent work (hillshade) scales best in shared memory; with message passing the
   cost of distributing and collecting the data takes a third of the run time even at 4 million
   cells, and all of it at 0.26 million.
2. For irregular work (viewshed) the assignment of work matters more than the paradigm: dynamic
   scheduling (OpenMP) and cyclic distribution (MPI) remove the imbalance that static blocks
   create, and are 9-25% faster.
3. Iterative work with a global test every pass (flood) is limited by synchronisation: a barrier
   or reduction costs tens of microseconds, so each pass needs much more work than that before
   extra workers help.
4. Speedup on this machine flattens after 4 workers because only 4 cores are performance cores.
   The Karp-Flatt metric separates such growing overheads from a true serial fraction.

## 9. Reproducing

```
make && make mpi
python3 scripts/bench.py cpu --workers 1 2 4 6 8 10
python3 scripts/plots.py
python3 scripts/dashboard.py     # results/dashboard.html
```
Then run `colab/gpu_runs.ipynb` for the GPU part and copy its `results/` back. See `README.md`
for Windows, macOS and Linux setup.
