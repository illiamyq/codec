#pragma once
#include <omp.h>

inline int g_threads = 1;

inline void set_threads(int n) {
    g_threads = n < 1 ? 1 : n;
    omp_set_num_threads(g_threads);
}