#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "me/me_gpu.hpp"

namespace me {

namespace {

constexpr int kThreads = 64;
constexpr int kBlockThreads = 128;
constexpr int kWarps = kBlockThreads / 32;
constexpr int kCurrBytes = kBlock * kBlock;

ME_HD inline int area_stride(int radius) {
    return ((2 * radius + kBlock + 3) / 4) * 4 + 4;
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

__device__ uint32_t sad_global(const uint8_t* a, const uint8_t* b, int stride) {
    uint32_t sum = 0;
    for (int y = 0; y < kBlock; y++) {
        for (int x = 0; x < kBlock; x++) {
            const int d = static_cast<int>(a[x]) - static_cast<int>(b[x]);
            sum += static_cast<uint32_t>(d < 0 ? -d : d);
        }
        a += stride;
        b += stride;
    }
    return sum;
}

__global__ void full_search_global(const uint8_t* __restrict__ ref, const uint8_t* __restrict__ curr, int width,
                                   int height, int radius, MotionVector* __restrict__ mv) {
    const int cols = width / kBlock;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cols * (height / kBlock)) return;
    const int bx = (index % cols) * kBlock;
    const int by = (index / cols) * kBlock;
    const int dx_min = window_min(bx, radius);
    const int dx_max = window_max(bx, width, radius);
    const int dy_min = window_min(by, radius);
    const int dy_max = window_max(by, height, radius);
    const uint8_t* block = curr + by * width + bx;
    uint64_t best_key = ~0ull;
    MotionVector best{};
    for (int dy = dy_min; dy <= dy_max; dy++) {
        const uint8_t* row = ref + (by + dy) * width + bx;
        for (int dx = dx_min; dx <= dx_max; dx++) {
            const uint32_t sad = sad_global(block, row + dx, width);
            const uint64_t key = candidate_key(sad, dx, dy);
            if (key < best_key) {
                best_key = key;
                best.dx = static_cast<int16_t>(dx);
                best.dy = static_cast<int16_t>(dy);
                best.sad = sad;
            }
        }
    }
    mv[index] = best;
}

__device__ uint32_t sad_shared(const uint8_t* block, const uint8_t* area, int stride) {
    uint32_t sum = 0;
    for (int y = 0; y < kBlock; y++) {
        for (int x = 0; x < kBlock; x++) {
            const int d = static_cast<int>(block[x]) - static_cast<int>(area[x]);
            sum += static_cast<uint32_t>(d < 0 ? -d : d);
        }
        block += kBlock;
        area += stride;
    }
    return sum;
}

__device__ uint32_t sad_vsad(const uint32_t* block, const uint32_t* area, int stride_words, int offset) {
    const uint32_t* row = area + (offset >> 2);
    const uint32_t shift = static_cast<uint32_t>(offset & 3) * 8;
    uint32_t sum = 0;
    for (int y = 0; y < kBlock; y++) {
        uint32_t low = row[0];
        for (int i = 0; i < kBlock / 4; i++) {
            const uint32_t high = row[i + 1];
            sum += __vsadu4(block[i], __funnelshift_r(low, high, shift));
            low = high;
        }
        block += kBlock / 4;
        row += stride_words;
    }
    return sum;
}

__device__ uint64_t warp_min(uint64_t value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint64_t other = __shfl_down_sync(0xffffffffu, value, offset);
        if (other < value) value = other;
    }
    return value;
}

template <bool kVsad>
__global__ void full_search_shared(const uint8_t* __restrict__ ref, const uint8_t* __restrict__ curr, int width,
                                   int height, int radius, MotionVector* __restrict__ mv) {
    extern __shared__ uint8_t sm[];
    __shared__ uint64_t warp_best[kWarps];
    uint8_t* block = sm;
    uint8_t* area = sm + kCurrBytes;
    const int tid = threadIdx.x;
    const int index = blockIdx.x;
    const int cols = width / kBlock;
    const int bx = (index % cols) * kBlock;
    const int by = (index / cols) * kBlock;
    const int dx_min = window_min(bx, radius);
    const int dy_min = window_min(by, radius);
    const int nx = window_max(bx, width, radius) - dx_min + 1;
    const int ny = window_max(by, height, radius) - dy_min + 1;
    const int area_width = nx + kBlock - 1;
    const int area_height = ny + kBlock - 1;
    const int stride = area_stride(radius);

    for (int i = tid; i < kCurrBytes; i += kBlockThreads) {
        block[i] = curr[(by + i / kBlock) * width + bx + i % kBlock];
    }
    const uint8_t* origin = ref + (by + dy_min) * width + bx + dx_min;
    for (int i = tid; i < area_width * area_height; i += kBlockThreads) {
        const int x = i % area_width;
        const int y = i / area_width;
        area[y * stride + x] = origin[y * width + x];
    }
    __syncthreads();

    uint64_t best = ~0ull;
    for (int k = tid; k < nx * ny; k += kBlockThreads) {
        const int ox = k % nx;
        const int oy = k / nx;
        uint32_t sad;
        if (kVsad) {
            sad = sad_vsad(reinterpret_cast<const uint32_t*>(block),
                           reinterpret_cast<const uint32_t*>(area + oy * stride), stride / 4, ox);
        } else {
            sad = sad_shared(block, area + oy * stride + ox, stride);
        }
        const uint64_t key = candidate_key(sad, dx_min + ox, dy_min + oy);
        if (key < best) best = key;
    }

    const int lane = tid % 32;
    best = warp_min(best);
    if (lane == 0) warp_best[tid / 32] = best;
    __syncthreads();
    if (tid < 32) {
        best = warp_min(lane < kWarps ? warp_best[lane] : ~0ull);
        if (lane == 0) {
            mv[index].dx = static_cast<int16_t>(static_cast<int>(best & 1023u) - 512);
            mv[index].dy = static_cast<int16_t>(static_cast<int>((best >> 10) & 1023u) - 512);
            mv[index].sad = static_cast<uint32_t>(best >> 32);
        }
    }
}

}

struct GpuSearch::Impl {
    GpuKernel kernel = GpuKernel::Shared;
    int width = 0;
    int height = 0;
    int radius = 0;
    int blocks = 0;
    size_t pixels = 0;
    uint8_t* ref = nullptr;
    uint8_t* curr = nullptr;
    MotionVector* mv = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t events[4] = {};

    void launch() {
        const size_t shared = kCurrBytes + static_cast<size_t>(area_stride(radius)) * (2 * radius + kBlock);
        if (kernel == GpuKernel::Global) {
            full_search_global<<<(blocks + kThreads - 1) / kThreads, kThreads, 0, stream>>>(ref, curr, width, height,
                                                                                            radius, mv);
        } else if (kernel == GpuKernel::Shared) {
            full_search_shared<false><<<blocks, kBlockThreads, shared, stream>>>(ref, curr, width, height, radius, mv);
        } else {
            full_search_shared<true><<<blocks, kBlockThreads, shared, stream>>>(ref, curr, width, height, radius, mv);
        }
        check(cudaGetLastError(), "uruchomienie kernela");
    }

    ~Impl() {
        cudaFree(ref);
        cudaFree(curr);
        cudaFree(mv);
        for (cudaEvent_t e : events) {
            if (e) cudaEventDestroy(e);
        }
        if (stream) cudaStreamDestroy(stream);
    }
};

GpuSearch::GpuSearch(int width, int height, int radius, GpuKernel kernel) : impl_(new Impl) {
    if (kernel != GpuKernel::Global && radius > kMaxSharedRadius) {
        throw std::runtime_error("kernele shared i vsad obsluguja R <= 96, uzyj --kernel global");
    }
    Impl& s = *impl_;
    s.kernel = kernel;
    s.width = width;
    s.height = height;
    s.radius = radius;
    s.blocks = (width / kBlock) * (height / kBlock);
    s.pixels = static_cast<size_t>(width) * height;
    check(cudaMalloc(&s.ref, s.pixels), "cudaMalloc ref");
    check(cudaMalloc(&s.curr, s.pixels), "cudaMalloc curr");
    check(cudaMalloc(&s.mv, s.blocks * sizeof(MotionVector)), "cudaMalloc mv");
    check(cudaStreamCreate(&s.stream), "cudaStreamCreate");
    for (cudaEvent_t& e : s.events) check(cudaEventCreate(&e), "cudaEventCreate");
    check(cudaMemsetAsync(s.ref, 0, s.pixels, s.stream), "cudaMemset ref");
    check(cudaMemsetAsync(s.curr, 0, s.pixels, s.stream), "cudaMemset curr");
    s.launch();
    check(cudaStreamSynchronize(s.stream), "rozgrzewka");
}

GpuSearch::~GpuSearch() = default;

GpuStageTimes GpuSearch::run(const Plane& ref, const Plane& curr, std::vector<MotionVector>& mv) {
    Impl& s = *impl_;
    if (ref.width != s.width || ref.height != s.height || curr.width != s.width || curr.height != s.height) {
        throw std::runtime_error("rozmiar klatki niezgodny z GpuSearch");
    }
    mv.resize(static_cast<size_t>(s.blocks));
    check(cudaEventRecord(s.events[0], s.stream), "event");
    check(cudaMemcpyAsync(s.ref, ref.data.data(), s.pixels, cudaMemcpyHostToDevice, s.stream), "H2D ref");
    check(cudaMemcpyAsync(s.curr, curr.data.data(), s.pixels, cudaMemcpyHostToDevice, s.stream), "H2D curr");
    check(cudaEventRecord(s.events[1], s.stream), "event");
    s.launch();
    check(cudaEventRecord(s.events[2], s.stream), "event");
    check(cudaMemcpyAsync(mv.data(), s.mv, mv.size() * sizeof(MotionVector), cudaMemcpyDeviceToHost, s.stream), "D2H");
    check(cudaEventRecord(s.events[3], s.stream), "event");
    check(cudaStreamSynchronize(s.stream), "synchronizacja");
    float ms[3] = {};
    for (int i = 0; i < 3; i++) check(cudaEventElapsedTime(&ms[i], s.events[i], s.events[i + 1]), "czas eventu");
    return GpuStageTimes{ms[0], ms[1], ms[2]};
}

}
