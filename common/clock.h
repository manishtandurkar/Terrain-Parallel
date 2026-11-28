/* clock.h - wall-clock time in milliseconds (Windows, Linux, macOS). */
#ifndef CLOCK_H
#define CLOCK_H

#ifdef _WIN32
#include <windows.h>
static inline double now_ms(void) {
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1e3 / (double)f.QuadPart;
}
#else
#include <time.h>
static inline double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
#endif

#endif
