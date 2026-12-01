#pragma once
#include <cstdint>
#include <vector>
#include "layout.hpp"
#include "tables.hpp"

struct RleSymbol {
    uint8_t rs;
    uint8_t size;
    uint16_t amp;
};

namespace cpu {

void pad_yuv420(const uint8_t* src, const Layout& layout,
                std::vector<uint8_t>& y, std::vector<uint8_t>& cb, std::vector<uint8_t>& cr);

void rgb_to_ycbcr(const uint8_t* rgb, const Layout& layout,
                  std::vector<uint8_t>& y, std::vector<uint8_t>& cb, std::vector<uint8_t>& cr);

void subsample_420(const std::vector<uint8_t>& cb_full, const std::vector<uint8_t>& cr_full,
                   const Layout& layout, std::vector<uint8_t>& cb, std::vector<uint8_t>& cr);

void split_blocks(const std::vector<uint8_t>& y, const std::vector<uint8_t>& cb,
                  const std::vector<uint8_t>& cr, const Layout& layout, std::vector<float>& blocks);

void dct_blocks(std::vector<float>& blocks, int nblocks);

void quantize(const std::vector<float>& blocks, const Layout& layout, const QuantTables& tables,
              std::vector<int16_t>& coef);

void zigzag(std::vector<int16_t>& coef, int nblocks);

void dpcm_dc(std::vector<int16_t>& coef, const Layout& layout, int restart);

void rle(const std::vector<int16_t>& coef, int nblocks,
         std::vector<RleSymbol>& symbols, std::vector<uint8_t>& counts);

void rle(const int16_t* coef, int nblocks,
         std::vector<RleSymbol>& symbols, std::vector<uint8_t>& counts);

}
