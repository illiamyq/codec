#include "gpu_pipeline.hpp"
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

namespace {

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

#define CUDA_CHECK(call) check((call), #call)

constexpr int kBlock1d = 256;
constexpr int kMaxOps = 11;
constexpr int kMaxEvents = kMaxOps + 1;

enum Stage { kH2d, kColor, kSubsample, kPad, kSplit, kDct, kQuant, kStageZigzag, kDpcm, kRle, kCompact, kD2h };

int grid_1d(size_t n) {
    return static_cast<int>((n + kBlock1d - 1) / kBlock1d);
}

dim3 grid_2d(int w, int h, dim3 block) {
    return dim3((static_cast<unsigned>(w) + block.x - 1) / block.x,
                (static_cast<unsigned>(h) + block.y - 1) / block.y);
}

template <class T>
T* alloc(size_t count) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
    return p;
}

template <class T>
T* alloc_host(size_t count) {
    T* p = nullptr;
    CUDA_CHECK(cudaMallocHost(&p, count * sizeof(T)));
    return p;
}

class EventTimer {
public:
    EventTimer(cudaEvent_t start, cudaEvent_t stop) : start_(start), stop_(stop) {
        CUDA_CHECK(cudaEventRecord(start_));
    }

    double stop() {
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop_));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

private:
    cudaEvent_t start_;
    cudaEvent_t stop_;
};

class HostTimer {
public:
    HostTimer() : start_(std::chrono::steady_clock::now()) {}

    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count();
    }

private:
    std::chrono::steady_clock::time_point start_;
};

struct Slot {
    uint8_t* h_in = nullptr;
    int16_t* h_coef = nullptr;
    RleSymbol* h_symbols = nullptr;
    int* h_offsets = nullptr;
    uint8_t* d_in = nullptr;
    uint8_t* d_y = nullptr;
    uint8_t* d_cb_full = nullptr;
    uint8_t* d_cr_full = nullptr;
    uint8_t* d_cb = nullptr;
    uint8_t* d_cr = nullptr;
    float* d_blocks = nullptr;
    int16_t* d_coef_q = nullptr;
    int16_t* d_coef_z = nullptr;
    RleSymbol* d_symbols = nullptr;
    RleSymbol* d_compact = nullptr;
    int* d_counts = nullptr;
    int* d_offsets = nullptr;
    void* d_scan_temp = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev[kMaxEvents] = {};
    cudaEvent_t evb[2] = {};
    int stage_of[kMaxOps] = {};
    int ops = 0;
    bool in_flight = false;
};

}

__constant__ float d_dct[64];
__constant__ uint8_t d_qluma[64];
__constant__ uint8_t d_qchroma[64];
__constant__ int d_zigzag[64];

__device__ inline uint8_t d_clamp8(float v) {
    v = v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v);
    return static_cast<uint8_t>(v + 0.5f);
}

__device__ inline int d_bit_size(int v) {
    int a = v < 0 ? -v : v;
    int s = 0;
    while (a) {
        s++;
        a >>= 1;
    }
    return s;
}

__device__ inline int d_amplitude(int v, int size) {
    return v >= 0 ? v : v + (1 << size) - 1;
}

__device__ inline RleSymbol d_make_symbol(int rs, int size, int amp) {
    RleSymbol s;
    s.rs = static_cast<uint8_t>(rs);
    s.size = static_cast<uint8_t>(size);
    s.amp = static_cast<uint16_t>(amp);
    return s;
}

__global__ void k_pad_plane(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    const int sx = x < sw ? x : sw - 1;
    const int sy = y < sh ? y : sh - 1;
    dst[static_cast<size_t>(y) * dw + x] = src[static_cast<size_t>(sy) * sw + sx];
}

__global__ void k_rgb_to_ycbcr(const uint8_t* rgb, int width, int height, int pw, int ph,
                               uint8_t* y, uint8_t* cb, uint8_t* cr) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= pw || row >= ph) return;
    const int sy = row < height ? row : height - 1;
    const int sx = col < width ? col : width - 1;
    const uint8_t* p = rgb + (static_cast<size_t>(sy) * width + sx) * 3;
    const float r = p[0];
    const float g = p[1];
    const float b = p[2];
    const size_t i = static_cast<size_t>(row) * pw + col;
    y[i] = d_clamp8(0.299f * r + 0.587f * g + 0.114f * b);
    cb[i] = d_clamp8(-0.168736f * r - 0.331264f * g + 0.5f * b + 128.0f);
    cr[i] = d_clamp8(0.5f * r - 0.418688f * g - 0.081312f * b + 128.0f);
}

__global__ void k_subsample(const uint8_t* cb_full, const uint8_t* cr_full, int pw, int cw, int ch,
                            uint8_t* cb, uint8_t* cr) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= cw || y >= ch) return;
    const size_t i = static_cast<size_t>(2 * y) * pw + 2 * x;
    const size_t j = i + pw;
    const size_t o = static_cast<size_t>(y) * cw + x;
    cb[o] = static_cast<uint8_t>((cb_full[i] + cb_full[i + 1] + cb_full[j] + cb_full[j + 1] + 2) >> 2);
    cr[o] = static_cast<uint8_t>((cr_full[i] + cr_full[i + 1] + cr_full[j] + cr_full[j + 1] + 2) >> 2);
}

__global__ void k_split_blocks(const uint8_t* y, const uint8_t* cb, const uint8_t* cr,
                               int pw, int cw, int mcu_cols, size_t total, float* blocks) {
    const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const size_t b = e >> 6;
    const int i = static_cast<int>(e & 63);
    const int r = i >> 3;
    const int c = i & 7;
    const size_t mcu = b / 6;
    const int k = static_cast<int>(b % 6);
    const int my = static_cast<int>(mcu / mcu_cols);
    const int mx = static_cast<int>(mcu % mcu_cols);
    const uint8_t* plane;
    int stride;
    int x0;
    int y0;
    if (k < 4) {
        plane = y;
        stride = pw;
        x0 = mx * 16 + (k & 1) * 8;
        y0 = my * 16 + (k >> 1) * 8;
    } else {
        plane = (k == 4) ? cb : cr;
        stride = cw;
        x0 = mx * 8;
        y0 = my * 8;
    }
    blocks[e] = static_cast<float>(plane[static_cast<size_t>(y0 + r) * stride + x0 + c]) - 128.0f;
}

constexpr int kDctBlocksPerCta = 4;

__global__ void k_dct_shared(float* blocks, int nblocks) {
    __shared__ float s_c[8 * 9];
    __shared__ float s_x[kDctBlocksPerCta][64];
    __shared__ float s_t[kDctBlocksPerCta][64];

    const int t = threadIdx.x;
    const int b = t >> 6;
    const int e = t & 63;
    const int u = e >> 3;
    const int w = e & 7;
    const size_t total = static_cast<size_t>(nblocks) * 64;
    const size_t idx = static_cast<size_t>(blockIdx.x) * kDctBlocksPerCta * 64 + t;

    if (t < 64) s_c[(t >> 3) * 9 + (t & 7)] = d_dct[t];
    s_x[b][e] = idx < total ? blocks[idx] : 0.0f;
    __syncthreads();

    float s = 0.0f;
    for (int k = 0; k < 8; k++) s += s_c[u * 9 + k] * s_x[b][k * 8 + w];
    s_t[b][e] = s;
    __syncthreads();

    float r = 0.0f;
    for (int k = 0; k < 8; k++) r += s_t[b][u * 8 + k] * s_c[w * 9 + k];
    if (idx < total) blocks[idx] = r;
}

__global__ void k_quantize(const float* blocks, size_t total, int16_t* coef) {
    const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const size_t b = e >> 6;
    const int i = static_cast<int>(e & 63);
    const float q = static_cast<float>((b % 6 < 4) ? d_qluma[i] : d_qchroma[i]);
    coef[e] = static_cast<int16_t>(lroundf(blocks[e] / q));
}

__global__ void k_zigzag(const int16_t* in, size_t total, int16_t* out) {
    const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const size_t b = e >> 6;
    const int i = static_cast<int>(e & 63);
    out[e] = in[(b << 6) + d_zigzag[i]];
}

__global__ void k_dpcm(int16_t* coef, int mcus, int seg_len, int segments) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= segments) return;
    int prev[3] = {0, 0, 0};
    const int first = s * seg_len;
    const int last = min(mcus, first + seg_len);
    for (int m = first; m < last; m++) {
        for (int k = 0; k < 6; k++) {
            const int comp = k < 4 ? 0 : k - 3;
            int16_t* blk = coef + (static_cast<size_t>(m) * 6 + k) * 64;
            const int dc = blk[0];
            blk[0] = static_cast<int16_t>(dc - prev[comp]);
            prev[comp] = dc;
        }
    }
}

__global__ void k_rle(const int16_t* coef, int nblocks, RleSymbol* symbols, int* counts) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const int16_t* blk = coef + static_cast<size_t>(b) * 64;
    RleSymbol* out = symbols + static_cast<size_t>(b) * 64;
    int n = 0;
    const int dc = blk[0];
    const int dc_size = d_bit_size(dc);
    out[n++] = d_make_symbol(dc_size, dc_size, d_amplitude(dc, dc_size));
    int last = 63;
    while (last > 0 && blk[last] == 0) last--;
    int run = 0;
    for (int i = 1; i <= last; i++) {
        const int v = blk[i];
        if (v == 0) {
            run++;
            continue;
        }
        while (run > 15) {
            out[n++] = d_make_symbol(0xF0, 0, 0);
            run -= 16;
        }
        const int size = d_bit_size(v);
        out[n++] = d_make_symbol((run << 4) | size, size, d_amplitude(v, size));
        run = 0;
    }
    if (last < 63) out[n++] = d_make_symbol(0x00, 0, 0);
    counts[b] = n;
}

__global__ void k_compact(const RleSymbol* symbols, const int* offsets, int nblocks, RleSymbol* compact) {
    const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(nblocks) * 64;
    if (e >= total) return;
    const int b = static_cast<int>(e >> 6);
    const int i = static_cast<int>(e & 63);
    const int start = offsets[b];
    const int count = offsets[b + 1] - start;
    if (i < count) compact[start + i] = symbols[e];
}

static void launch_color(const Layout& l, const Slot& s, cudaStream_t st) {
    const dim3 block(32, 8);
    k_rgb_to_ycbcr<<<grid_2d(l.pw, l.ph, block), block, 0, st>>>(
        s.d_in, l.width, l.height, l.pw, l.ph, s.d_y, s.d_cb_full, s.d_cr_full);
}

static void launch_subsample(const Layout& l, const Slot& s, cudaStream_t st) {
    const dim3 block(32, 8);
    k_subsample<<<grid_2d(l.cw, l.ch, block), block, 0, st>>>(
        s.d_cb_full, s.d_cr_full, l.pw, l.cw, l.ch, s.d_cb, s.d_cr);
}

static void launch_pad(const Layout& l, const Slot& s, cudaStream_t st) {
    const int cw0 = (l.width + 1) / 2;
    const int ch0 = (l.height + 1) / 2;
    const uint8_t* src_cb = s.d_in + static_cast<size_t>(l.width) * l.height;
    const uint8_t* src_cr = src_cb + static_cast<size_t>(cw0) * ch0;
    const dim3 block(32, 8);
    k_pad_plane<<<grid_2d(l.pw, l.ph, block), block, 0, st>>>(s.d_in, l.width, l.height, s.d_y, l.pw, l.ph);
    k_pad_plane<<<grid_2d(l.cw, l.ch, block), block, 0, st>>>(src_cb, cw0, ch0, s.d_cb, l.cw, l.ch);
    k_pad_plane<<<grid_2d(l.cw, l.ch, block), block, 0, st>>>(src_cr, cw0, ch0, s.d_cr, l.cw, l.ch);
}

static void launch_split(const Layout& l, const Slot& s, cudaStream_t st) {
    const size_t total = static_cast<size_t>(l.blocks) * 64;
    k_split_blocks<<<grid_1d(total), kBlock1d, 0, st>>>(s.d_y, s.d_cb, s.d_cr, l.pw, l.cw, l.mcu_cols, total, s.d_blocks);
}

static void launch_dct(const Layout& l, const Slot& s, cudaStream_t st) {
    const int grid = (l.blocks + kDctBlocksPerCta - 1) / kDctBlocksPerCta;
    k_dct_shared<<<grid, kDctBlocksPerCta * 64, 0, st>>>(s.d_blocks, l.blocks);
}

static void launch_quant(const Layout& l, const Slot& s, cudaStream_t st) {
    const size_t total = static_cast<size_t>(l.blocks) * 64;
    k_quantize<<<grid_1d(total), kBlock1d, 0, st>>>(s.d_blocks, total, s.d_coef_q);
}

static void launch_zigzag(const Layout& l, const Slot& s, cudaStream_t st) {
    const size_t total = static_cast<size_t>(l.blocks) * 64;
    k_zigzag<<<grid_1d(total), kBlock1d, 0, st>>>(s.d_coef_q, total, s.d_coef_z);
}

static void launch_dpcm(const Layout& l, int restart, const Slot& s, cudaStream_t st) {
    const int seg_len = restart > 0 ? restart : l.mcus;
    const int segments = (l.mcus + seg_len - 1) / seg_len;
    k_dpcm<<<grid_1d(static_cast<size_t>(segments)), kBlock1d, 0, st>>>(s.d_coef_z, l.mcus, seg_len, segments);
}

static void launch_rle(const Layout& l, const Slot& s, cudaStream_t st) {
    k_rle<<<grid_1d(static_cast<size_t>(l.blocks)), kBlock1d, 0, st>>>(s.d_coef_z, l.blocks, s.d_symbols, s.d_counts);
}

static void launch_compact(const Layout& l, size_t scan_bytes, const Slot& s, cudaStream_t st) {
    size_t bytes = scan_bytes;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(s.d_scan_temp, bytes, s.d_counts, s.d_offsets, l.blocks + 1, st));
    const size_t total = static_cast<size_t>(l.blocks) * 64;
    k_compact<<<grid_1d(total), kBlock1d, 0, st>>>(s.d_symbols, s.d_offsets, l.blocks, s.d_compact);
}

struct GpuPipeline::Impl {
    Layout layout{};
    bool rgb = false;
    bool rle_gpu = false;
    size_t frame_bytes = 0;
    size_t coef_bytes = 0;
    size_t scan_bytes = 0;
    int restart = 0;
    std::vector<Slot> slots;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;

    ~Impl() {
        for (Slot& s : slots) {
            cudaFree(s.d_in);
            cudaFree(s.d_y);
            cudaFree(s.d_cb_full);
            cudaFree(s.d_cr_full);
            cudaFree(s.d_cb);
            cudaFree(s.d_cr);
            cudaFree(s.d_blocks);
            cudaFree(s.d_coef_q);
            cudaFree(s.d_coef_z);
            cudaFree(s.d_symbols);
            cudaFree(s.d_compact);
            cudaFree(s.d_counts);
            cudaFree(s.d_offsets);
            cudaFree(s.d_scan_temp);
            cudaFreeHost(s.h_in);
            cudaFreeHost(s.h_coef);
            cudaFreeHost(s.h_symbols);
            cudaFreeHost(s.h_offsets);
            for (cudaEvent_t e : s.ev) {
                if (e) cudaEventDestroy(e);
            }
            for (cudaEvent_t e : s.evb) {
                if (e) cudaEventDestroy(e);
            }
            if (s.stream) cudaStreamDestroy(s.stream);
        }
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
    }
};

GpuPipeline::GpuPipeline(const Layout& layout, bool rgb_input, size_t frame_bytes,
                         const QuantTables& tables, int restart, int slots, bool rle_on_gpu)
    : impl_(new Impl) {
    Impl& m = *impl_;
    m.layout = layout;
    m.rgb = rgb_input;
    m.rle_gpu = rle_on_gpu;
    m.frame_bytes = frame_bytes;
    m.restart = restart;
    const size_t plane_px = static_cast<size_t>(layout.pw) * layout.ph;
    const size_t chroma_px = static_cast<size_t>(layout.cw) * layout.ch;
    const size_t block_elems = static_cast<size_t>(layout.blocks) * 64;
    const size_t blocks_plus_one = static_cast<size_t>(layout.blocks) + 1;
    m.coef_bytes = block_elems * sizeof(int16_t);
    if (rle_on_gpu) {
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(static_cast<void*>(nullptr), m.scan_bytes,
                                                 static_cast<int*>(nullptr), static_cast<int*>(nullptr),
                                                 layout.blocks + 1));
    }
    m.slots.resize(static_cast<size_t>(slots < 1 ? 1 : slots));
    for (Slot& s : m.slots) {
        s.h_in = alloc_host<uint8_t>(frame_bytes);
        s.d_in = alloc<uint8_t>(frame_bytes);
        s.d_y = alloc<uint8_t>(plane_px);
        if (rgb_input) {
            s.d_cb_full = alloc<uint8_t>(plane_px);
            s.d_cr_full = alloc<uint8_t>(plane_px);
        }
        s.d_cb = alloc<uint8_t>(chroma_px);
        s.d_cr = alloc<uint8_t>(chroma_px);
        s.d_blocks = alloc<float>(block_elems);
        s.d_coef_q = alloc<int16_t>(block_elems);
        s.d_coef_z = alloc<int16_t>(block_elems);
        if (rle_on_gpu) {
            s.d_symbols = alloc<RleSymbol>(block_elems);
            s.d_compact = alloc<RleSymbol>(block_elems);
            s.d_counts = alloc<int>(blocks_plus_one);
            s.d_offsets = alloc<int>(blocks_plus_one);
            s.d_scan_temp = alloc<unsigned char>(m.scan_bytes > 0 ? m.scan_bytes : 1);
            CUDA_CHECK(cudaMemset(s.d_counts + layout.blocks, 0, sizeof(int)));
            s.h_symbols = alloc_host<RleSymbol>(block_elems);
            s.h_offsets = alloc_host<int>(blocks_plus_one);
            for (cudaEvent_t& e : s.evb) CUDA_CHECK(cudaEventCreate(&e));
        } else {
            s.h_coef = alloc_host<int16_t>(block_elems);
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
        for (cudaEvent_t& e : s.ev) CUDA_CHECK(cudaEventCreate(&e));
    }
    CUDA_CHECK(cudaEventCreate(&m.ev_start));
    CUDA_CHECK(cudaEventCreate(&m.ev_stop));
    CUDA_CHECK(cudaMemcpyToSymbol(d_dct, dct_matrix(), sizeof(float) * 64));
    CUDA_CHECK(cudaMemcpyToSymbol(d_qluma, tables.luma, 64));
    CUDA_CHECK(cudaMemcpyToSymbol(d_qchroma, tables.chroma, 64));
    CUDA_CHECK(cudaMemcpyToSymbol(d_zigzag, kZigzag, sizeof(int) * 64));
}

GpuPipeline::~GpuPipeline() = default;

uint8_t* GpuPipeline::input(int slot) {
    return impl_->slots.at(static_cast<size_t>(slot)).h_in;
}

const int16_t* GpuPipeline::coefficients(int slot) const {
    return impl_->slots.at(static_cast<size_t>(slot)).h_coef;
}

const RleSymbol* GpuPipeline::symbols(int slot) const {
    return impl_->slots.at(static_cast<size_t>(slot)).h_symbols;
}

const int* GpuPipeline::offsets(int slot) const {
    return impl_->slots.at(static_cast<size_t>(slot)).h_offsets;
}

void GpuPipeline::submit(int slot) {
    Impl& m = *impl_;
    Slot& s = m.slots.at(static_cast<size_t>(slot));
    const Layout& l = m.layout;
    CUDA_CHECK(cudaEventRecord(s.ev[0], s.stream));
    int k = 0;
    auto mark = [&](Stage stage) {
        CUDA_CHECK(cudaGetLastError());
        s.stage_of[k] = stage;
        CUDA_CHECK(cudaEventRecord(s.ev[k + 1], s.stream));
        k++;
    };
    CUDA_CHECK(cudaMemcpyAsync(s.d_in, s.h_in, m.frame_bytes, cudaMemcpyHostToDevice, s.stream));
    mark(kH2d);
    if (m.rgb) {
        launch_color(l, s, s.stream);
        mark(kColor);
        launch_subsample(l, s, s.stream);
        mark(kSubsample);
    } else {
        launch_pad(l, s, s.stream);
        mark(kPad);
    }
    launch_split(l, s, s.stream);
    mark(kSplit);
    launch_dct(l, s, s.stream);
    mark(kDct);
    launch_quant(l, s, s.stream);
    mark(kQuant);
    launch_zigzag(l, s, s.stream);
    mark(kStageZigzag);
    launch_dpcm(l, m.restart, s, s.stream);
    mark(kDpcm);
    if (m.rle_gpu) {
        launch_rle(l, s, s.stream);
        mark(kRle);
        launch_compact(l, m.scan_bytes, s, s.stream);
        mark(kCompact);
        CUDA_CHECK(cudaMemcpyAsync(s.h_offsets, s.d_offsets, (static_cast<size_t>(l.blocks) + 1) * sizeof(int),
                                   cudaMemcpyDeviceToHost, s.stream));
        mark(kD2h);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(s.h_coef, s.d_coef_z, m.coef_bytes, cudaMemcpyDeviceToHost, s.stream));
        mark(kD2h);
    }
    s.ops = k;
    s.in_flight = true;
    cudaStreamQuery(s.stream);
    cudaGetLastError();
}

void GpuPipeline::wait(int slot) {
    Impl& m = *impl_;
    Slot& s = m.slots.at(static_cast<size_t>(slot));
    if (!s.in_flight) return;
    CUDA_CHECK(cudaEventSynchronize(s.ev[s.ops]));
    if (m.rle_gpu) {
        const int total = s.h_offsets[m.layout.blocks];
        if (total < 0 || static_cast<size_t>(total) > static_cast<size_t>(m.layout.blocks) * 64) {
            throw std::runtime_error("wait: bledna liczba symboli RLE");
        }
        CUDA_CHECK(cudaEventRecord(s.evb[0], s.stream));
        CUDA_CHECK(cudaMemcpyAsync(s.h_symbols, s.d_compact, static_cast<size_t>(total) * sizeof(RleSymbol),
                                   cudaMemcpyDeviceToHost, s.stream));
        CUDA_CHECK(cudaEventRecord(s.evb[1], s.stream));
        CUDA_CHECK(cudaEventSynchronize(s.evb[1]));
    }
    s.in_flight = false;
}

GpuTimes GpuPipeline::times(int slot) {
    Impl& m = *impl_;
    Slot& s = m.slots.at(static_cast<size_t>(slot));
    GpuTimes t;
    for (int k = 0; k < s.ops; k++) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, s.ev[k], s.ev[k + 1]));
        switch (s.stage_of[k]) {
        case kH2d: t.h2d += ms; break;
        case kColor: t.color += ms; break;
        case kSubsample: t.subsample += ms; break;
        case kPad: t.pad += ms; break;
        case kSplit: t.split += ms; break;
        case kDct: t.dct += ms; break;
        case kQuant: t.quant += ms; break;
        case kStageZigzag: t.zigzag += ms; break;
        case kDpcm: t.dpcm += ms; break;
        case kRle: t.rle += ms; break;
        case kCompact: t.compact += ms; break;
        case kD2h: t.d2h += ms; break;
        default: break;
        }
    }
    if (m.rle_gpu) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, s.evb[0], s.evb[1]));
        t.d2h += ms;
    }
    return t;
}

double GpuPipeline::upload(const uint8_t* frame, size_t bytes) {
    Impl& m = *impl_;
    if (bytes != m.frame_bytes) throw std::runtime_error("upload: zly rozmiar klatki");
    HostTimer timer;
    CUDA_CHECK(cudaMemcpy(m.slots[0].d_in, frame, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.elapsed_ms();
}

double GpuPipeline::color() {
    Impl& m = *impl_;
    if (!m.rgb) throw std::runtime_error("color: wejscie nie jest RGB");
    EventTimer timer(m.ev_start, m.ev_stop);
    launch_color(m.layout, m.slots[0], 0);
    return timer.stop();
}

double GpuPipeline::subsample() {
    Impl& m = *impl_;
    if (!m.rgb) throw std::runtime_error("subsample: wejscie nie jest RGB");
    EventTimer timer(m.ev_start, m.ev_stop);
    launch_subsample(m.layout, m.slots[0], 0);
    return timer.stop();
}

double GpuPipeline::pad() {
    Impl& m = *impl_;
    if (m.rgb) throw std::runtime_error("pad: wejscie jest RGB");
    EventTimer timer(m.ev_start, m.ev_stop);
    launch_pad(m.layout, m.slots[0], 0);
    return timer.stop();
}

double GpuPipeline::split_blocks() {
    Impl& m = *impl_;
    EventTimer timer(m.ev_start, m.ev_stop);
    launch_split(m.layout, m.slots[0], 0);
    return timer.stop();
}

double GpuPipeline::dct() {
    Impl& m = *impl_;
    EventTimer timer(m.ev_start, m.ev_stop);
    launch_dct(m.layout, m.slots[0], 0);
    return timer.stop();
}

double GpuPipeline::quantize() {
    Impl& m = *impl_;
    EventTimer timer(m.ev_start, m.ev_stop);
    launch_quant(m.layout, m.slots[0], 0);
    return timer.stop();
}

double GpuPipeline::zigzag() {
    Impl& m = *impl_;
    EventTimer timer(m.ev_start, m.ev_stop);
    launch_zigzag(m.layout, m.slots[0], 0);
    return timer.stop();
}

double GpuPipeline::dpcm() {
    Impl& m = *impl_;
    EventTimer timer(m.ev_start, m.ev_stop);
    launch_dpcm(m.layout, m.restart, m.slots[0], 0);
    return timer.stop();
}

double GpuPipeline::rle() {
    Impl& m = *impl_;
    if (!m.rle_gpu) throw std::runtime_error("rle: potok zbudowany bez RLE na GPU");
    EventTimer timer(m.ev_start, m.ev_stop);
    launch_rle(m.layout, m.slots[0], 0);
    return timer.stop();
}

double GpuPipeline::compact() {
    Impl& m = *impl_;
    if (!m.rle_gpu) throw std::runtime_error("compact: potok zbudowany bez RLE na GPU");
    EventTimer timer(m.ev_start, m.ev_stop);
    launch_compact(m.layout, m.scan_bytes, m.slots[0], 0);
    return timer.stop();
}

double GpuPipeline::download_coef(std::vector<int16_t>& coef) {
    Impl& m = *impl_;
    const size_t total = static_cast<size_t>(m.layout.blocks) * 64;
    coef.resize(total);
    HostTimer timer;
    CUDA_CHECK(cudaMemcpy(coef.data(), m.slots[0].d_coef_z, total * sizeof(int16_t), cudaMemcpyDeviceToHost));
    return timer.elapsed_ms();
}

void GpuPipeline::read_color(std::vector<uint8_t>& y, std::vector<uint8_t>& cb_full, std::vector<uint8_t>& cr_full) {
    Impl& m = *impl_;
    const size_t n = static_cast<size_t>(m.layout.pw) * m.layout.ph;
    y.resize(n);
    cb_full.resize(n);
    cr_full.resize(n);
    CUDA_CHECK(cudaMemcpy(y.data(), m.slots[0].d_y, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cb_full.data(), m.slots[0].d_cb_full, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cr_full.data(), m.slots[0].d_cr_full, n, cudaMemcpyDeviceToHost));
}

void GpuPipeline::read_planes(std::vector<uint8_t>& y, std::vector<uint8_t>& cb, std::vector<uint8_t>& cr) {
    Impl& m = *impl_;
    const size_t n = static_cast<size_t>(m.layout.pw) * m.layout.ph;
    const size_t nc = static_cast<size_t>(m.layout.cw) * m.layout.ch;
    y.resize(n);
    cb.resize(nc);
    cr.resize(nc);
    CUDA_CHECK(cudaMemcpy(y.data(), m.slots[0].d_y, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cb.data(), m.slots[0].d_cb, nc, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cr.data(), m.slots[0].d_cr, nc, cudaMemcpyDeviceToHost));
}

void GpuPipeline::read_blocks(std::vector<float>& blocks) {
    Impl& m = *impl_;
    const size_t total = static_cast<size_t>(m.layout.blocks) * 64;
    blocks.resize(total);
    CUDA_CHECK(cudaMemcpy(blocks.data(), m.slots[0].d_blocks, total * sizeof(float), cudaMemcpyDeviceToHost));
}

void GpuPipeline::read_quant(std::vector<int16_t>& coef) {
    Impl& m = *impl_;
    const size_t total = static_cast<size_t>(m.layout.blocks) * 64;
    coef.resize(total);
    CUDA_CHECK(cudaMemcpy(coef.data(), m.slots[0].d_coef_q, total * sizeof(int16_t), cudaMemcpyDeviceToHost));
}

void GpuPipeline::read_rle_fixed(std::vector<RleSymbol>& symbols, std::vector<int>& counts) {
    Impl& m = *impl_;
    const size_t nb = static_cast<size_t>(m.layout.blocks);
    symbols.resize(nb * 64);
    counts.resize(nb);
    CUDA_CHECK(cudaMemcpy(symbols.data(), m.slots[0].d_symbols, nb * 64 * sizeof(RleSymbol), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(counts.data(), m.slots[0].d_counts, nb * sizeof(int), cudaMemcpyDeviceToHost));
}

void GpuPipeline::read_compact(std::vector<RleSymbol>& symbols, std::vector<int>& offsets) {
    Impl& m = *impl_;
    const size_t nb = static_cast<size_t>(m.layout.blocks);
    offsets.resize(nb + 1);
    CUDA_CHECK(cudaMemcpy(offsets.data(), m.slots[0].d_offsets, (nb + 1) * sizeof(int), cudaMemcpyDeviceToHost));
    symbols.resize(static_cast<size_t>(offsets[nb]));
    CUDA_CHECK(cudaMemcpy(symbols.data(), m.slots[0].d_compact, symbols.size() * sizeof(RleSymbol), cudaMemcpyDeviceToHost));
}