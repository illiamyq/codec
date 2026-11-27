#include <cstdio>
#include <vector>
#include "huffman.hpp"
#include "jpeg_writer.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    std::printf("%s: %s\n", ok ? "OK" : "BLAD", name);
    if (!ok) failures++;
}

bool code_is(const HuffCode& table, int symbol, unsigned code, int length) {
    return table.code[symbol] == code && table.length[symbol] == length;
}

void test_huffman_codes() {
    const HuffCode& dc = huff_code(false, false);
    const HuffCode& ac = huff_code(true, false);
    const bool ok = code_is(dc, 2, 0x3, 3) && code_is(ac, 0x00, 0xA, 4) && code_is(ac, 0x01, 0x0, 2) &&
                    code_is(ac, 0x12, 0x1B, 5) && code_is(ac, 0x21, 0x1C, 5);
    check(ok, "kody Huffmana zgodne z przykladem z Wallace'a (sekcja 7.3)");
}

void test_bit_writer() {
    std::vector<uint8_t> out;
    BitWriter writer(out);
    writer.put(0xFF, 8);
    writer.put(0x5, 3);
    writer.flush();
    writer.put(0x1, 1);
    writer.marker(0xD0);
    const std::vector<uint8_t> expected = {0xFF, 0x00, 0xBF, 0xFF, 0x00, 0xFF, 0xD0};
    check(out == expected, "BitWriter: byte stuffing, dopelnienie jedynkami, marker");
}

void test_wallace_block() {
    const RleSymbol block[] = {
        {2, 2, 3}, {0x12, 2, 1}, {0x01, 1, 0}, {0x01, 1, 0}, {0x01, 1, 0}, {0x21, 1, 0}, {0x00, 0, 0}};
    std::vector<uint8_t> out;
    BitWriter writer(out);
    encode_block(writer, block, 7, huff_code(false, false), huff_code(true, false));
    writer.flush();
    const std::vector<uint8_t> expected = {0x7E, 0xD0, 0x07, 0x15};
    check(out == expected, "blok z przykladu Wallace'a: 31 bitow z przykladu + 1 bit dopelnienia");
}

void test_restart_markers() {
    const Layout layout = make_layout(64, 16);
    std::vector<RleSymbol> symbols(static_cast<size_t>(layout.blocks) * 64, RleSymbol{0, 0, 0});
    std::vector<uint8_t> counts(static_cast<size_t>(layout.blocks), 1);
    std::vector<uint8_t> out;
    encode_scan(out, symbols, counts, layout, 2);
    const std::vector<uint8_t> expected = {0, 0, 0, 0xFF, 0xD0, 0, 0, 0};
    check(out == expected, "encode_scan: marker RST0 co 2 MCU, bez markera po ostatnim segmencie");
}

}

int main() {
    test_huffman_codes();
    test_bit_writer();
    test_wallace_block();
    test_restart_markers();
    std::printf(failures == 0 ? "WSZYSTKIE TESTY OK\n" : "BLEDY: %d\n", failures);
    return failures == 0 ? 0 : 1;
}