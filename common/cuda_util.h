/* cuda_util.h - error checking and event timing for the CUDA programs. */
#ifndef CUDA_UTIL_H
#define CUDA_UTIL_H

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call) do {                                              \
    cudaError_t e_ = (call);                                               \
    if (e_ != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), \
                __FILE__, __LINE__);                                       \
        exit(1);                                                           \
    }                                                                      \
} while (0)

/* Milliseconds between two recorded events. */
static inline float event_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms;
    CUDA_CHECK(cudaEventSynchronize(b));
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

#endif
