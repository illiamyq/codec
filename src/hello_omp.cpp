#include <cstdio>
#include <omp.h>

int main() {
    int n = 0;
#pragma omp parallel
    {
#pragma omp single
        n = omp_get_num_threads();
    }
    std::printf("omp threads: %d\n", n);
    return 0;
}