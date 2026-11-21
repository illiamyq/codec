#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("blad: %s\n", cudaGetErrorString(e)); return 1; } } while (0)

__global__ void add(const int* a, const int* b, int* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    std::printf("gpu: %s, sm_%d%d, %zu MiB\n", p.name, p.major, p.minor, p.totalGlobalMem >> 20);

    const int n = 1 << 20;
    const size_t bytes = n * sizeof(int);
    std::vector<int> ha(n), hb(n), hc(n);
    for (int i = 0; i < n; i++) { ha[i] = i; hb[i] = 2 * i; }

    int* da, * db, * dc;
    CHECK(cudaMalloc(&da, bytes));
    CHECK(cudaMalloc(&db, bytes));
    CHECK(cudaMalloc(&dc, bytes));
    CHECK(cudaMemcpy(da, ha.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(db, hb.data(), bytes, cudaMemcpyHostToDevice));

    add << <(n + 255) / 256, 256 >> > (da, db, dc, n);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(hc.data(), dc, bytes, cudaMemcpyDeviceToHost));

    int bad = 0;
    for (int i = 0; i < n; i++) if (hc[i] != 3 * i) bad++;
    std::printf("bledy: %d\n", bad);

    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
    return bad ? 1 : 0;
}