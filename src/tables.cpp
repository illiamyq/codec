#include "tables.hpp"
#include <algorithm>
#include <array>
#include <cmath>


// zizgzag w walace fig 3 https://www.comp.nus.edu.sg/~cs5342/readings/wallace.pdf
const int kZigzag[64] = {
    0,  1,  8,  16, 9,  2,  3,  10,
    17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63};
// w kZigzag[i] to indeks (wiersz*8 + kolumna) wspolczynnika,

// wzory https://www.w3.org/Graphics/JPEG/jfif3.pdf, https://afni.nimh.nih.gov/afni/doc/source/jcparam_8c-source.html
namespace {

const int kBaseLuma[64] = {
    16, 11, 10, 16, 24,  40,  51,  61,
    12, 12, 14, 19, 26,  58,  60,  55,
    14, 13, 16, 24, 40,  57,  69,  56,
    14, 17, 22, 29, 51,  87,  80,  62,
    18, 22, 37, 56, 68,  109, 103, 77,
    24, 35, 55, 64, 81,  104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99};

const int kBaseChroma[64] = {
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99};

// jak w libjpeg (jpeg_add_quant_table): (baza * skala + 50) / 100,
// ograniczony do 1 - (2^8-1), bo tyle dopuszcza JPEG baseline 
uint8_t scale_entry(int base, int scale) {
    const int v = (base * scale + 50) / 100;
    return static_cast<uint8_t>(std::min(255, std::max(1, v)));
}

}
// Q=50 daje tablice bazowa, Q=100 same jedynki (najmniejsza strata).
QuantTables make_quant_tables(int quality) {
    quality = std::min(100, std::max(1, quality));
    const int scale = quality < 50 ? 5000 / quality : 200 - 2 * quality;
    QuantTables t{};
    for (int i = 0; i < 64; i++) {
        t.luma[i] = scale_entry(kBaseLuma[i], scale);
        t.chroma[i] = scale_entry(kBaseChroma[i], scale);
    }
    return t;
}

const float* dct_matrix() {
    // macierz C[u][x] = 0.5 * alpha(u) * cos((2x+1) * u * pi / 16), alpha(0) = 1/sqrt(2),
    // i wazne dla u > 0 alpha = 1. -> wtedy F = C * X * C^T to wzor 1 z wallace:
    // F(u,v) = 1/4 C(u) C(v) suma suma f(x,y) cos((2x+1)u pi/16) cos((2y+1)v pi/16).
    static const std::array<float, 64> m = [] {
        std::array<float, 64> a{};
        const double pi = 3.14159265358979323846;
        for (int u = 0; u < 8; u++) {
            for (int x = 0; x < 8; x++) {
                const double alpha = u == 0 ? std::sqrt(0.5) : 1.0;
                a[u * 8 + x] = static_cast<float>(0.5 * alpha * std::cos((2 * x + 1) * u * pi / 16.0));
            }
        }
        return a;
    }();
    return m.data();
}