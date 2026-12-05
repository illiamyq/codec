#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "layout.hpp"
#include "stages_cpu.hpp"
#include "tables.hpp"

struct GpuTimes {
    double h2d = 0.0;
    double color = 0.0;
    double subsample = 0.0;
    double pad = 0.0;
    double split = 0.0;
    double dct = 0.0;
    double quant = 0.0;
    double zigzag = 0.0;
    double dpcm = 0.0;
    double rle = 0.0;
    double compact = 0.0;
    double d2h = 0.0;
};

class GpuPipeline {
public:
    GpuPipeline(const Layout& layout, bool rgb_input, size_t frame_bytes,
                const QuantTables& tables, int restart, int slots = 1, bool rle_on_gpu = false);
    ~GpuPipeline();
    GpuPipeline(const GpuPipeline&) = delete;
    GpuPipeline& operator=(const GpuPipeline&) = delete;

    uint8_t* input(int slot);
    void submit(int slot);
    void wait(int slot);
    const int16_t* coefficients(int slot) const;
    const RleSymbol* symbols(int slot) const;
    const int* offsets(int slot) const;
    GpuTimes times(int slot);

    double upload(const uint8_t* frame, size_t bytes);
    double color();
    double subsample();
    double pad();
    double split_blocks();
    double dct();
    double quantize();
    double zigzag();
    double dpcm();
    double rle();
    double compact();
    double download_coef(std::vector<int16_t>& coef);

    void read_color(std::vector<uint8_t>& y, std::vector<uint8_t>& cb_full, std::vector<uint8_t>& cr_full);
    void read_planes(std::vector<uint8_t>& y, std::vector<uint8_t>& cb, std::vector<uint8_t>& cr);
    void read_blocks(std::vector<float>& blocks);
    void read_quant(std::vector<int16_t>& coef);
    void read_rle_fixed(std::vector<RleSymbol>& symbols, std::vector<int>& counts);
    void read_compact(std::vector<RleSymbol>& symbols, std::vector<int>& offsets);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};