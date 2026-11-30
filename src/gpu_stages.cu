#include "gpu_pipeline.hpp"
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>

namespace {

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

#define CUDA_CHECK(call) check((call), #call)

constexpr int kBlock1d = 256;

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

}

__constant__ float d_dct[64];
__constant__ uint8_t d_qluma[64];
__constant__ uint8_t d_qchroma[64];
__constant__ int d_zigzag[64];

__device__ inline uint8_t d_clamp8(float v) {
    v = v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v);
    return static_cast<uint8_t>(v + 0.5f);
}

// dopelnia plaszczyzne powielajac ostatnia kolumne i wiersz; watek na piksel wyniku
__global__ void k_pad_plane(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    const int sx = x < sw ? x : sw - 1;
    const int sy = y < sh ? y : sh - 1;
    dst[static_cast<size_t>(y) * dw + x] = src[static_cast<size_t>(sy) * sw + sx];
}

// RGB -> YCbCr (te same wzory co na CPU); watek na piksel plaszczyzny po dopelnieniu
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

// srednia z 2x2 dla Cb i Cr; watek na piksel chrominancji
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

// uklada piksele w bloki 8x8 w kolejnosci MCU i odejmuje 128; watek na element bloku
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

// DCT jeden watek na blok, ten sam kod co na CPU (baza do optymalizacji w kroku 8)
__global__ void k_dct(float* blocks, int nblocks) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    float tmp[64];
    float* x = blocks + static_cast<size_t>(b) * 64;
    for (int u = 0; u < 8; u++) {
        for (int j = 0; j < 8; j++) {
            float s = 0.0f;
            for (int k = 0; k < 8; k++) s += d_dct[u * 8 + k] * x[k * 8 + j];
            tmp[u * 8 + j] = s;
        }
    }
    for (int u = 0; u < 8; u++) {
        for (int v = 0; v < 8; v++) {
            float s = 0.0f;
            for (int k = 0; k < 8; k++) s += tmp[u * 8 + k] * d_dct[v * 8 + k];
            x[u * 8 + v] = s;
        }
    }
}

// kwantyzacja: watek na wspolczynnik; bloki 0..3 w MCU to Y, 4 i 5 to Cb i Cr
__global__ void k_quantize(const float* blocks, size_t total, int16_t* coef) {
    const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const size_t b = e >> 6;
    const int i = static_cast<int>(e & 63);
    const float q = static_cast<float>((b % 6 < 4) ? d_qluma[i] : d_qchroma[i]);
    coef[e] = static_cast<int16_t>(lroundf(blocks[e] / q));
}

// zigzag poza miejscem (osobne bufory wejscia i wyjscia); watek na wspolczynnik
__global__ void k_zigzag(const int16_t* in, size_t total, int16_t* out) {
    const size_t e = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= total) return;
    const size_t b = e >> 6;
    const int i = static_cast<int>(e & 63);
    out[e] = in[(b << 6) + d_zigzag[i]];
}

// DPCM dla DC: watek na segment restartu, MCU po kolei w ramach segmentu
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

struct GpuPipeline::Impl {
    Layout layout{};
    bool rgb = false;
    size_t frame_bytes = 0;
    int restart = 0;
    uint8_t* d_in = nullptr;
    uint8_t* d_y = nullptr;
    uint8_t* d_cb_full = nullptr;
    uint8_t* d_cr_full = nullptr;
    uint8_t* d_cb = nullptr;
    uint8_t* d_cr = nullptr;
    float* d_blocks = nullptr;
    int16_t* d_coef_q = nullptr;
    int16_t* d_coef_z = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;

    ~Impl() {
        cudaFree(d_in);
        cudaFree(d_y);
        cudaFree(d_cb_full);
        cudaFree(d_cr_full);
        cudaFree(d_cb);
        cudaFree(d_cr);
        cudaFree(d_blocks);
        cudaFree(d_coef_q);
        cudaFree(d_coef_z);
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
    }
};

GpuPipeline::GpuPipeline(const Layout& layout, bool rgb_input, size_t frame_bytes,
                         const QuantTables& tables, int restart)
    : impl_(new Impl) {
    Impl& m = *impl_;
    m.layout = layout;
    m.rgb = rgb_input;
    m.frame_bytes = frame_bytes;
    m.restart = restart;
    const size_t plane_px = static_cast<size_t>(layout.pw) * layout.ph;
    const size_t chroma_px = static_cast<size_t>(layout.cw) * layout.ch;
    const size_t block_elems = static_cast<size_t>(layout.blocks) * 64;
    m.d_in = alloc<uint8_t>(frame_bytes);
    m.d_y = alloc<uint8_t>(plane_px);
    if (rgb_input) {
        m.d_cb_full = alloc<uint8_t>(plane_px);
        m.d_cr_full = alloc<uint8_t>(plane_px);
    }
    m.d_cb = alloc<uint8_t>(chroma_px);
    m.d_cr = alloc<uint8_t>(chroma_px);
    m.d_blocks = alloc<float>(block_elems);
    m.d_coef_q = alloc<int16_t>(block_elems);
    m.d_coef_z = alloc<int16_t>(block_elems);
    CUDA_CHECK(cudaEventCreate(&m.ev_start));
    CUDA_CHECK(cudaEventCreate(&m.ev_stop));
    CUDA_CHECK(cudaMemcpyToSymbol(d_dct, dct_matrix(), sizeof(float) * 64));
    CUDA_CHECK(cudaMemcpyToSymbol(d_qluma, tables.luma, 64));
    CUDA_CHECK(cudaMemcpyToSymbol(d_qchroma, tables.chroma, 64));
    CUDA_CHECK(cudaMemcpyToSymbol(d_zigzag, kZigzag, sizeof(int) * 64));
}

GpuPipeline::~GpuPipeline() = default;

double GpuPipeline::upload(const uint8_t* frame, size_t bytes) {
    Impl& m = *impl_;
    if (bytes != m.frame_bytes) throw std::runtime_error("upload: zly rozmiar klatki");
    HostTimer timer;
    CUDA_CHECK(cudaMemcpy(m.d_in, frame, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.elapsed_ms();
}

double GpuPipeline::color() {
    Impl& m = *impl_;
    if (!m.rgb) throw std::runtime_error("color: wejscie nie jest RGB");
    const Layout& l = m.layout;
    const dim3 block(32, 8);
    const dim3 grid = grid_2d(l.pw, l.ph, block);
    EventTimer timer(m.ev_start, m.ev_stop);
    k_rgb_to_ycbcr<<<grid, block>>>(m.d_in, l.width, l.height, l.pw, l.ph, m.d_y, m.d_cb_full, m.d_cr_full);
    return timer.stop();
}

double GpuPipeline::subsample() {
    Impl& m = *impl_;
    if (!m.rgb) throw std::runtime_error("subsample: wejscie nie jest RGB");
    const Layout& l = m.layout;
    const dim3 block(32, 8);
    const dim3 grid = grid_2d(l.cw, l.ch, block);
    EventTimer timer(m.ev_start, m.ev_stop);
    k_subsample<<<grid, block>>>(m.d_cb_full, m.d_cr_full, l.pw, l.cw, l.ch, m.d_cb, m.d_cr);
    return timer.stop();
}

double GpuPipeline::pad() {
    Impl& m = *impl_;
    if (m.rgb) throw std::runtime_error("pad: wejscie jest RGB");
    const Layout& l = m.layout;
    const int cw0 = (l.width + 1) / 2;
    const int ch0 = (l.height + 1) / 2;
    const uint8_t* src_cb = m.d_in + static_cast<size_t>(l.width) * l.height;
    const uint8_t* src_cr = src_cb + static_cast<size_t>(cw0) * ch0;
    const dim3 block(32, 8);
    const dim3 grid_y = grid_2d(l.pw, l.ph, block);
    const dim3 grid_c = grid_2d(l.cw, l.ch, block);
    EventTimer timer(m.ev_start, m.ev_stop);
    k_pad_plane<<<grid_y, block>>>(m.d_in, l.width, l.height, m.d_y, l.pw, l.ph);
    k_pad_plane<<<grid_c, block>>>(src_cb, cw0, ch0, m.d_cb, l.cw, l.ch);
    k_pad_plane<<<grid_c, block>>>(src_cr, cw0, ch0, m.d_cr, l.cw, l.ch);
    return timer.stop();
}

double GpuPipeline::split_blocks() {
    Impl& m = *impl_;
    const Layout& l = m.layout;
    const size_t total = static_cast<size_t>(l.blocks) * 64;
    EventTimer timer(m.ev_start, m.ev_stop);
    k_split_blocks<<<grid_1d(total), kBlock1d>>>(m.d_y, m.d_cb, m.d_cr, l.pw, l.cw, l.mcu_cols, total, m.d_blocks);
    return timer.stop();
}

double GpuPipeline::dct() {
    Impl& m = *impl_;
    EventTimer timer(m.ev_start, m.ev_stop);
    k_dct<<<grid_1d(static_cast<size_t>(m.layout.blocks)), kBlock1d>>>(m.d_blocks, m.layout.blocks);
    return timer.stop();
}

double GpuPipeline::quantize() {
    Impl& m = *impl_;
    const size_t total = static_cast<size_t>(m.layout.blocks) * 64;
    EventTimer timer(m.ev_start, m.ev_stop);
    k_quantize<<<grid_1d(total), kBlock1d>>>(m.d_blocks, total, m.d_coef_q);
    return timer.stop();
}

double GpuPipeline::zigzag() {
    Impl& m = *impl_;
    const size_t total = static_cast<size_t>(m.layout.blocks) * 64;
    EventTimer timer(m.ev_start, m.ev_stop);
    k_zigzag<<<grid_1d(total), kBlock1d>>>(m.d_coef_q, total, m.d_coef_z);
    return timer.stop();
}

double GpuPipeline::dpcm() {
    Impl& m = *impl_;
    const int mcus = m.layout.mcus;
    const int seg_len = m.restart > 0 ? m.restart : mcus;
    const int segments = (mcus + seg_len - 1) / seg_len;
    EventTimer timer(m.ev_start, m.ev_stop);
    k_dpcm<<<grid_1d(static_cast<size_t>(segments)), kBlock1d>>>(m.d_coef_z, mcus, seg_len, segments);
    return timer.stop();
}

double GpuPipeline::download_coef(std::vector<int16_t>& coef) {
    Impl& m = *impl_;
    const size_t total = static_cast<size_t>(m.layout.blocks) * 64;
    coef.resize(total);
    HostTimer timer;
    CUDA_CHECK(cudaMemcpy(coef.data(), m.d_coef_z, total * sizeof(int16_t), cudaMemcpyDeviceToHost));
    return timer.elapsed_ms();
}

void GpuPipeline::read_color(std::vector<uint8_t>& y, std::vector<uint8_t>& cb_full, std::vector<uint8_t>& cr_full) {
    Impl& m = *impl_;
    const size_t n = static_cast<size_t>(m.layout.pw) * m.layout.ph;
    y.resize(n);
    cb_full.resize(n);
    cr_full.resize(n);
    CUDA_CHECK(cudaMemcpy(y.data(), m.d_y, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cb_full.data(), m.d_cb_full, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cr_full.data(), m.d_cr_full, n, cudaMemcpyDeviceToHost));
}

void GpuPipeline::read_planes(std::vector<uint8_t>& y, std::vector<uint8_t>& cb, std::vector<uint8_t>& cr) {
    Impl& m = *impl_;
    const size_t n = static_cast<size_t>(m.layout.pw) * m.layout.ph;
    const size_t nc = static_cast<size_t>(m.layout.cw) * m.layout.ch;
    y.resize(n);
    cb.resize(nc);
    cr.resize(nc);
    CUDA_CHECK(cudaMemcpy(y.data(), m.d_y, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cb.data(), m.d_cb, nc, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cr.data(), m.d_cr, nc, cudaMemcpyDeviceToHost));
}

void GpuPipeline::read_blocks(std::vector<float>& blocks) {
    Impl& m = *impl_;
    const size_t total = static_cast<size_t>(m.layout.blocks) * 64;
    blocks.resize(total);
    CUDA_CHECK(cudaMemcpy(blocks.data(), m.d_blocks, total * sizeof(float), cudaMemcpyDeviceToHost));
}

void GpuPipeline::read_quant(std::vector<int16_t>& coef) {
    Impl& m = *impl_;
    const size_t total = static_cast<size_t>(m.layout.blocks) * 64;
    coef.resize(total);
    CUDA_CHECK(cudaMemcpy(coef.data(), m.d_coef_q, total * sizeof(int16_t), cudaMemcpyDeviceToHost));
}