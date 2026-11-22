#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "layout.hpp"
#include "stages_cpu.hpp"
#include "tables.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    std::printf("%s: %s\n", ok ? "OK" : "BLAD", name);
    if (!ok) failures++;
}

void test_zigzag() {
    bool seen[64] = {};
    for (int i = 0; i < 64; i++) seen[kZigzag[i]] = true;
    bool all = true;
    for (int i = 0; i < 64; i++) all = all && seen[i];
    check(all && kZigzag[0] == 0 && kZigzag[1] == 1 && kZigzag[2] == 8 && kZigzag[63] == 63,
          "zigzag jest permutacja 0..63");
}

void test_dct() {
    std::srand(1);
    std::vector<float> block(64);
    for (float& v : block) v = static_cast<float>(std::rand() % 256) - 128.0f;
    std::vector<float> fast = block;
    cpu::dct_blocks(fast, 1);
    const double pi = 3.14159265358979323846;
    double max_err = 0.0;
    for (int u = 0; u < 8; u++) {
        for (int v = 0; v < 8; v++) {
            double sum = 0.0;
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    sum += block[r * 8 + c] * std::cos((2 * r + 1) * u * pi / 16.0) *
                           std::cos((2 * c + 1) * v * pi / 16.0);
                }
            }
            const double cu = u == 0 ? std::sqrt(0.5) : 1.0;
            const double cv = v == 0 ? std::sqrt(0.5) : 1.0;
            const double ref = 0.25 * cu * cv * sum;
            max_err = std::fmax(max_err, std::fabs(ref - fast[u * 8 + v]));
        }
    }
    check(max_err < 1e-2, "DCT zgodna ze wzorem naiwnym");
    std::printf("  max blad DCT: %g\n", max_err);
}

void test_constant_block() {
    std::vector<float> block(64, 10.0f);
    cpu::dct_blocks(block, 1);
    bool ok = std::fabs(block[0] - 80.0f) < 1e-3f;
    for (int i = 1; i < 64; i++) ok = ok && std::fabs(block[i]) < 1e-3f;
    check(ok, "staly blok daje tylko DC rowne 8 * wartosc");
}

int decode_value(int amp, int size) {
    if (size == 0) return 0;
    return amp >= (1 << (size - 1)) ? amp : amp - (1 << size) + 1;
}

void test_rle() {
    std::srand(2);
    const int nblocks = 200;
    std::vector<int16_t> coef(static_cast<size_t>(nblocks) * 64, 0);
    for (int b = 0; b < nblocks; b++) {
        int16_t* blk = coef.data() + static_cast<size_t>(b) * 64;
        blk[0] = static_cast<int16_t>(std::rand() % 2001 - 1000);
        const int density = b % 4 == 0 ? 90 : (b % 4 == 1 ? 20 : (b % 4 == 2 ? 3 : 0));
        for (int i = 1; i < 64; i++) {
            if (std::rand() % 100 < density) blk[i] = static_cast<int16_t>(std::rand() % 41 - 20);
        }
    }
    coef[static_cast<size_t>(7) * 64 + 63] = 7;

    std::vector<RleSymbol> symbols;
    std::vector<uint8_t> counts;
    cpu::rle(coef, nblocks, symbols, counts);

    bool ok = true;
    for (int b = 0; b < nblocks && ok; b++) {
        const RleSymbol* s = symbols.data() + static_cast<size_t>(b) * 64;
        int16_t rebuilt[64] = {};
        rebuilt[0] = static_cast<int16_t>(decode_value(s[0].amp, s[0].size));
        int idx = 1;
        for (int i = 1; i < counts[b]; i++) {
            if (s[i].rs == 0x00) break;
            if (s[i].rs == 0xF0) {
                idx += 16;
                continue;
            }
            idx += s[i].rs >> 4;
            if (idx > 63) {
                ok = false;
                break;
            }
            rebuilt[idx++] = static_cast<int16_t>(decode_value(s[i].amp, s[i].size));
        }
        for (int i = 0; i < 64; i++) {
            if (rebuilt[i] != coef[static_cast<size_t>(b) * 64 + i]) ok = false;
        }
    }
    check(ok, "RLE: wspolczynniki odtwarzaja sie z symboli (w tym ZRL i EOB)");
}

void test_dpcm() {
    const Layout layout = make_layout(16 * 5, 16);
    std::vector<int16_t> coef(static_cast<size_t>(layout.blocks) * 64, 0);
    std::srand(3);
    for (int b = 0; b < layout.blocks; b++) coef[static_cast<size_t>(b) * 64] = static_cast<int16_t>(std::rand() % 400 - 200);
    const std::vector<int16_t> original = coef;
    cpu::dpcm_dc(coef, layout, 2);
    int prev[3] = {0, 0, 0};
    bool ok = true;
    for (int m = 0; m < layout.mcus; m++) {
        if (m % 2 == 0) prev[0] = prev[1] = prev[2] = 0;
        for (int k = 0; k < 6; k++) {
            const int comp = k < 4 ? 0 : k - 3;
            const size_t b = static_cast<size_t>(m) * 6 + k;
            prev[comp] += coef[b * 64];
            if (prev[comp] != original[b * 64]) ok = false;
        }
    }
    check(ok, "DPCM: suma przyrostow odtwarza DC, reset co segment");
}

}

int main() {
    test_zigzag();
    test_dct();
    test_constant_block();
    test_rle();
    test_dpcm();
    std::printf(failures == 0 ? "WSZYSTKIE TESTY OK\n" : "BLEDY: %d\n", failures);
    return failures == 0 ? 0 : 1;
}