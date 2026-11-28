/* omp_info.h - name of the schedule picked at run time through OMP_SCHEDULE. */
#ifndef OMP_INFO_H
#define OMP_INFO_H

#include <omp.h>

static inline const char *omp_schedule_name(void) {
    omp_sched_t kind;
    int chunk;
    omp_get_schedule(&kind, &chunk);
    switch (kind & ~omp_sched_monotonic) {
        case omp_sched_static:  return "static";
        case omp_sched_dynamic: return "dynamic";
        case omp_sched_guided:  return "guided";
        default:                return "auto";
    }
}

#endif
