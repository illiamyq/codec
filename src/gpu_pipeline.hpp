#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "layout.hpp"
#include "tables.hpp"

class GpuPipeline {
public:
    GpuPipeline(const Layout& layout, bool rgb_input, size_t frame_bytes,
                const QuantTables& tables, int restart);
    ~GpuPipeline();
    GpuPipeline(const GpuPipeline&) = delete;
    GpuPipeline& operator=(const GpuPipeline&) = delete;

    double upload(const uint8_t* frame, size_t bytes);
    double color();
    double subsample();
    double pad();
    double split_blocks();
    double dct();
    double quantize();
    double zigzag();
    double dpcm();
    double download_coef(std::vector<int16_t>& coef);

    void read_color(std::vector<uint8_t>& y, std::vector<uint8_t>& cb_full, std::vector<uint8_t>& cr_full);
    void read_planes(std::vector<uint8_t>& y, std::vector<uint8_t>& cb, std::vector<uint8_t>& cr);
    void read_blocks(std::vector<float>& blocks);
    void read_quant(std::vector<int16_t>& coef);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};