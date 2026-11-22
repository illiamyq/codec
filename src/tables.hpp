#pragma once
#include <cstdint>

extern const int kZigzag[64];

struct QuantTables {
    uint8_t luma[64];
    uint8_t chroma[64];
};

QuantTables make_quant_tables(int quality);
const float* dct_matrix();