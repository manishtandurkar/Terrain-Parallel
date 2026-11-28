# PAGP Terrain Parallel

CS372IA Parallel Architecture and GPU Programming, course project.

How much faster do three grid computations run with shared-memory threads (OpenMP),
distributed processes (MPI) and a GPU (CUDA, OpenACC), and what limits each one?

The test data is a real elevation grid (Copernicus GLO-30 DEM, Kodagu, Western Ghats, 30 m cells)
at 512x512, 1024x1024 and 2048x2048 (up to 4.2 million cells). The terrain is only the input:
the project is about the parallelisation.

## The three workloads

They were chosen because each one stresses parallel hardware in a different way.

| Workload | Pattern | What limits it |
|---|---|---|
| Hillshade (Horn 3x3 stencil) | regular: same work per cell, neighbours only | memory bandwidth; halo exchange in MPI |
| Viewshed (line-of-sight ray march) | irregular: 1 to ~2000 steps per cell | load balance (CPU), warp divergence (GPU) |
| Flood fill (iterative propagation) | many passes, each with a global "anything changed?" test | synchronisation every pass |

The per-cell maths of each workload is written once, in `common/terrain.h`. Every version calls
those same functions; the versions differ only in how the cells are divided among workers. With
CUDA the same functions compile for the device (`__host__ __device__`), and with OpenACC they
are `acc routine seq`.

## What each version demonstrates

| | Hillshade | Viewshed | Flood fill |
|---|---|---|---|
| OpenMP (Unit II) | `parallel for`, no synchronisation in the loop | `schedule(static / dynamic / guided)`, per-thread busy time | one parallel region for the whole run, barriers + `reduction(\|:changed)` per pass |
| MPI (Unit IV) | `MPI_Cart_create`, `Scatterv` / `Gatherv`, non-blocking halo exchange overlapped with compute | `Bcast` of the grid, block vs cyclic rows, `Reduce` | halo exchange (`Sendrecv`) + `Allreduce(LOR)` every pass |
| CUDA (Unit III) | global memory vs `__shared__` tile with halo + `__syncthreads()`, `__constant__`, block size 8/16/32 | one thread per cell, warp divergence (peak vs valley observer) | one launch per pass, `atomicOr` flag, 4-byte copy back per pass |
| OpenACC (Unit V) | `data` region + `parallel loop collapse(2)` | same, with a device routine | resident `data` region vs copying every pass |

Unit I (performance): every run reports time; `scripts/plots.py` computes speedup,
efficiency, the Karp-Flatt serial fraction at each p, and a least-squares Amdahl fit.

Correctness: every parallel output grid is compared cell by cell with the serial output
(`bin/compare`). CPU versions must match exactly; GPU hillshade may differ by at most 0.05 (of
255) because the GPU's `atanf`/`cosf` round differently; viewshed and flood must match exactly
everywhere.

## Layout

```
common/      grid.h (raster I/O), clock.h (timer), terrain.h (the three per-cell kernels),
             omp_info.h, mpi_rows.h (row decomposition + halo exchange), cuda_util.h
src/serial/  baselines              src/openmp/   shared memory
src/mpi/     distributed memory     src/openacc/  directives (GPU)
src/cuda/    explicit GPU kernels
tools/compare.c    cell-by-cell checker; tools/omp_barrier.c  cost of one OpenMP barrier
scripts/bench.py   runs everything, verifies, writes results/csv/*.csv   (standard library only)
scripts/plots.py   graphs + results/summary.md                           (needs matplotlib)
scripts/dashboard.py  results/dashboard.html: every result on one offline page (needs matplotlib)
colab/gpu_runs.ipynb   builds and benchmarks CUDA + OpenACC on a Colab GPU
data/        input grids (.bin float32 row-major + .meta header)
results/     csv/, graphs/, summary.md
report/REPORT.md
```

## Build and run

Every program prints one line, `RESULT key=value ...`, and writes its output grid.

```
make                 # serial + OpenMP + compare
make mpi             # MPI
python3 scripts/bench.py cpu      # add --workers 1 2 4 8 --sizes 512 1024 2048 --reps 5
python3 scripts/plots.py
python3 scripts/dashboard.py     # then open results/dashboard.html in a browser
```

Run a single program by hand:

```
OMP_NUM_THREADS=8 OMP_SCHEDULE=dynamic,1 bin/viewshed_omp data/kodagu_2048 out/vs peak
mpirun -np 4 bin/flood_mpi data/kodagu_2048 out/fl 30
bin/compare out/ref_flood_2048x2048 out/fl
```

### macOS
```
brew install gcc open-mpi
python3 -m venv .venv && .venv/bin/pip install matplotlib
make && make mpi
.venv/bin/python scripts/bench.py cpu && .venv/bin/python scripts/plots.py && .venv/bin/python scripts/dashboard.py
```
Apple's `cc` has no OpenMP, so the Makefile picks Homebrew's `gcc-NN` and makes Open MPI's
`mpicc` use the same compiler.

### Windows
1. Install [MSYS2](https://www.msys2.org). In the MSYS2 UCRT64 shell:
   `pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-make mingw-w64-ucrt-x86_64-msmpi`
   and add `C:\msys64\ucrt64\bin` to PATH.
2. Install Microsoft MPI (`msmpisetup.exe`, the runtime with `mpiexec`).
3. Install Python 3 and `pip install matplotlib`.
4. In PowerShell or cmd, in the project folder:
```
mingw32-make
mingw32-make mpi
python scripts\bench.py cpu
python scripts\plots.py
python scripts\dashboard.py
```

### Linux
`sudo apt install gcc make openmpi-bin libopenmpi-dev python3-matplotlib`, then as for macOS.

### GPU (CUDA + OpenACC)
Open `colab/gpu_runs.ipynb` in Google Colab with a GPU runtime, upload a zip of this folder,
and run the cells. It installs `nvc` (NVIDIA HPC SDK) for OpenACC, runs `make gpu` and
`scripts/bench.py gpu`, and gives back `results/csv/gpu.csv` plus the GPU graphs. On any Linux
machine with an NVIDIA GPU, `make gpu && python3 scripts/bench.py gpu` does the same.

Without a GPU, the OpenACC code can still be checked for correctness with GCC's host fallback:
`make acc ACC=gcc ACCFLAGS="-O3 -fopenacc -Icommon"` (on macOS use `ACC=gcc-NN`; this runs on the CPU, so its times mean nothing).

## Results

Open `results/dashboard.html` in a browser for everything on one page (maps, interactive charts,
every run). Also `results/summary.md` (tables) and `report/REPORT.md` (discussion).
