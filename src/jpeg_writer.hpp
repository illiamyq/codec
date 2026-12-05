#pragma once
#include <cstdint>
#include <vector>
#include "huffman.hpp"
#include "layout.hpp"
#include "stages_cpu.hpp"
#include "tables.hpp"

class BitWriter {
public:
    explicit BitWriter(std::vector<uint8_t>& out) : out_(out) {}
    void put(uint32_t bits, int count);
    void flush();
    void marker(uint8_t code);

private:
    std::vector<uint8_t>& out_;
    uint32_t acc_ = 0;
    int used_ = 0;
};

void encode_block(BitWriter& writer, const RleSymbol* symbols, int count,
                  const HuffCode& dc, const HuffCode& ac);

void write_headers(std::vector<uint8_t>& out, const Layout& layout, const QuantTables& tables, int restart);

void encode_scan(std::vector<uint8_t>& out, const std::vector<RleSymbol>& symbols,
                 const std::vector<uint8_t>& counts, const Layout& layout, int restart);

void encode_scan_compact(std::vector<uint8_t>& out, const RleSymbol* symbols, const int* offsets,
        const Layout& layout, int restart);

void write_eoi(std::vector<uint8_t>& out);