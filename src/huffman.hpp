#pragma once
#include <cstdint>

struct HuffSpec {
    uint8_t bits[16];
    const uint8_t* vals;
    int count;
};

struct HuffCode {
    uint16_t code[256];
    uint8_t length[256];
};

const HuffSpec& huff_spec(bool ac, bool chroma);
const HuffCode& huff_code(bool ac, bool chroma);