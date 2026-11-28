# PAGP Terrain Parallel - build
#
#   make          serial + OpenMP + compare tool   (any OS with gcc)
#   make mpi      MPI versions                     (Open MPI / MPICH / MS-MPI)
#   make gpu      CUDA + OpenACC versions          (Linux + NVIDIA GPU, e.g. Colab)
#   make clean
#
# Serial, OpenMP and MPI are built with the same C compiler and flags, so
# speedups compare like with like.

W       := hillshade viewshed flood
CFLAGS  := -O3 -Wall -Wextra -std=gnu11 -Icommon
NVCC    ?= nvcc
NVFLAGS ?= -O3 -arch=native -Icommon
ACC     ?= nvc
ACCFLAGS ?= -O3 -acc -gpu=ccnative -Minfo=accel -Icommon

ifeq ($(OS),Windows_NT)
  # MSYS2 UCRT64 gcc; MPI headers/lib from the MSYS2 package mingw-w64-ucrt-x86_64-msmpi,
  # mpiexec from Microsoft's MS-MPI runtime installer.
  EXE      := .exe
  CC       := gcc
  MPICC    := gcc
  CFLAGS   += -D__USE_MINGW_ANSI_STDIO=1
  MPI_LIBS := -lmsmpi
  RMDIR    := rmdir /s /q
else
  EXE   :=
  MPICC ?= mpicc
  RMDIR := rm -rf
  ifeq ($(shell uname -s),Darwin)
    # Apple's cc has no OpenMP: use Homebrew gcc (brew install gcc), and make
    # Open MPI's mpicc wrap the same compiler.
    CC := $(firstword $(wildcard /opt/homebrew/bin/gcc-[0-9]* /usr/local/bin/gcc-[0-9]*) gcc)
    export OMPI_CC := $(CC)
  else
    CC := gcc
  endif
endif

HDR := common/grid.h common/clock.h common/terrain.h

SERIAL := $(W:%=bin/%_serial$(EXE))
OMP    := $(W:%=bin/%_omp$(EXE))
MPI    := $(W:%=bin/%_mpi$(EXE))
ACCB   := $(W:%=bin/%_acc)
CUDA   := $(W:%=bin/%_cuda)
TOOLS  := bin/compare$(EXE) bin/omp_barrier$(EXE)

.PHONY: all cpu mpi gpu cuda acc clean
all cpu: $(SERIAL) $(OMP) $(TOOLS) | out
mpi:  $(MPI) | out
gpu:  $(SERIAL) bin/compare$(EXE) cuda acc | out
cuda: $(CUDA)
acc:  $(ACCB)

bin/%_serial$(EXE): src/serial/%.c $(HDR) | bin
	$(CC) $(CFLAGS) $< -o $@ -lm

bin/%_omp$(EXE): src/openmp/%.c $(HDR) common/omp_info.h | bin
	$(CC) $(CFLAGS) -fopenmp $< -o $@ -lm

bin/%_mpi$(EXE): src/mpi/%.c $(HDR) common/mpi_rows.h | bin
	$(MPICC) $(CFLAGS) $(MPI_CFLAGS) $< -o $@ $(MPI_LIBS) -lm

bin/%_acc: src/openacc/%.c $(HDR) | bin
	$(ACC) $(ACCFLAGS) $< -o $@ -lm

bin/%_cuda: src/cuda/%.cu $(HDR) common/cuda_util.h | bin
	$(NVCC) $(NVFLAGS) $< -o $@

bin/compare$(EXE): tools/compare.c common/grid.h | bin
	$(CC) $(CFLAGS) $< -o $@ -lm

bin/omp_barrier$(EXE): tools/omp_barrier.c | bin
	$(CC) $(CFLAGS) -fopenmp $< -o $@

bin out:
	mkdir $@

clean:
	-$(RMDIR) bin out
