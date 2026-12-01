#include "stages_cpu.hpp"
#include <algorithm>
#include <cmath>
#include "parallel.hpp"

// potok jak w jpeg baseline https://www.comp.nus.edu.sg/~cs5342/readings/wallace.pdf
// TODO huffman pozniej
// rownoleglosc OpenMP: przy g_threads = 1 (urzadzenie cpu) petle ida sekwencyjnie, przy g_threads > 1 (omp) rownolegle

namespace {

uint8_t clamp8(float v) {
    v = v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v);
    return static_cast<uint8_t>(v + 0.5f);
}

void pad_plane(const uint8_t* src, int sw, int sh, int dw, int dh, std::vector<uint8_t>& dst) {
    // dopelnia for each row and column, repeat last pixel in row/column if needed
    dst.resize(static_cast<size_t>(dw) * dh);
    // rozne wiersze dla roznych watkow
#pragma omp parallel for num_threads(g_threads) if (g_threads > 1)
    for (int y = 0; y < dh; y++) {
        const uint8_t* row = src + static_cast<size_t>(std::min(y, sh - 1)) * sw;
        uint8_t* out = dst.data() + static_cast<size_t>(y) * dw;
        for (int x = 0; x < dw; x++) out[x] = row[std::min(x, sw - 1)];
    }
}

int bit_size(int v) {
    int a = v < 0 ? -v : v;
    int s = 0;
    while (a) {
        s++;
        a >>= 1;
    }
    return s;
}

// dla v >= 0 sama wartosc, dla v < 0 v-1 
int amplitude(int v, int size) {
    return v >= 0 ? v : v + (1 << size) - 1;
}

RleSymbol make_symbol(int rs, int size, int amp) {
    return RleSymbol{static_cast<uint8_t>(rs), static_cast<uint8_t>(size), static_cast<uint16_t>(amp)};
}

}

namespace cpu {

// 4:2:0
void pad_yuv420(const uint8_t* src, const Layout& layout,
                std::vector<uint8_t>& y, std::vector<uint8_t>& cb, std::vector<uint8_t>& cr) {
    const int cw0 = (layout.width + 1) / 2;
    const int ch0 = (layout.height + 1) / 2;
    const uint8_t* src_cb = src + static_cast<size_t>(layout.width) * layout.height;
    const uint8_t* src_cr = src_cb + static_cast<size_t>(cw0) * ch0;
    pad_plane(src, layout.width, layout.height, layout.pw, layout.ph, y);
    pad_plane(src_cb, cw0, ch0, layout.cw, layout.ch, cb);
    pad_plane(src_cr, cw0, ch0, layout.cw, layout.ch, cr);
}

void rgb_to_ycbcr(const uint8_t* rgb, const Layout& layout,
                  std::vector<uint8_t>& y, std::vector<uint8_t>& cb, std::vector<uint8_t>& cr) {
    const size_t n = static_cast<size_t>(layout.pw) * layout.ph;
    y.resize(n);
    cb.resize(n);
    cr.resize(n);
    // rozne wiersze obrazu dla roznych watkow
#pragma omp parallel for num_threads(g_threads) if (g_threads > 1)
    for (int row = 0; row < layout.ph; row++) {
        const uint8_t* line = rgb + static_cast<size_t>(std::min(row, layout.height - 1)) * layout.width * 3;
        for (int col = 0; col < layout.pw; col++) {
            const uint8_t* p = line + static_cast<size_t>(std::min(col, layout.width - 1)) * 3;
            const float r = p[0];
            const float g = p[1];
            const float b = p[2];
            const size_t i = static_cast<size_t>(row) * layout.pw + col;
            y[i] = clamp8(0.299f * r + 0.587f * g + 0.114f * b);
            cb[i] = clamp8(-0.168736f * r - 0.331264f * g + 0.5f * b + 128.0f);
            cr[i] = clamp8(0.5f * r - 0.418688f * g - 0.081312f * b + 128.0f);
        }
    }
}

// 4:2:0: cb i cr w polowie y srednia z 2x2 z zaokragleniem
// (wsp probkowania Y: 2x2, Cb i Cr: 1x1 jak wallace 6.1)
void subsample_420(const std::vector<uint8_t>& cb_full, const std::vector<uint8_t>& cr_full,
                   const Layout& layout, std::vector<uint8_t>& cb, std::vector<uint8_t>& cr) {
    cb.resize(static_cast<size_t>(layout.cw) * layout.ch);
    cr.resize(static_cast<size_t>(layout.cw) * layout.ch);
    // rozne wiersze chrominancji dla roznych watkow
#pragma omp parallel for num_threads(g_threads) if (g_threads > 1)
    for (int y = 0; y < layout.ch; y++) {
        for (int x = 0; x < layout.cw; x++) {
            const size_t i = static_cast<size_t>(2 * y) * layout.pw + 2 * x;
            const size_t j = i + layout.pw;
            const size_t o = static_cast<size_t>(y) * layout.cw + x;
            cb[o] = static_cast<uint8_t>((cb_full[i] + cb_full[i + 1] + cb_full[j] + cb_full[j + 1] + 2) >> 2);
            cr[o] = static_cast<uint8_t>((cr_full[i] + cr_full[i + 1] + cr_full[j] + cr_full[j + 1] + 2) >> 2);
        }
    }
}

void split_blocks(const std::vector<uint8_t>& y, const std::vector<uint8_t>& cb,
                  const std::vector<uint8_t>& cr, const Layout& layout, std::vector<float>& blocks) {
    blocks.resize(static_cast<size_t>(layout.blocks) * 64);
    // jedna petla po liniowym numerze MCU zamiast podwojnej (my, mx): MSVC ma OpenMP 2.0 bez collapse,
    // a wiecej MCU niz wierszy MCU lepiej rozkladaja sie na watki
#pragma omp parallel for num_threads(g_threads) if (g_threads > 1)
    for (int m = 0; m < layout.mcus; m++) {
        const int my = m / layout.mcu_cols;
        const int mx = m % layout.mcu_cols;
        // MCU na ktorym (lewy gorny, prawy gorny, lewy dolny, prawy dolny), potem Cb, potem Cr.
        const size_t mcu = static_cast<size_t>(m);
        for (int k = 0; k < 6; k++) {
            const uint8_t* plane;
            int stride;
            int x0;
            int y0;
            if (k < 4) {
                plane = y.data();
                stride = layout.pw;
                x0 = mx * 16 + (k & 1) * 8;
                y0 = my * 16 + (k >> 1) * 8;
            } else {
                plane = (k == 4 ? cb : cr).data();
                stride = layout.cw;
                x0 = mx * 8;
                y0 = my * 8;
            }
            float* dst = blocks.data() + (mcu * 6 + k) * 64;
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    dst[r * 8 + c] = static_cast<float>(plane[static_cast<size_t>(y0 + r) * stride + x0 + c]) - 128.0f;
                }
            }
        }
    }
}

// najpierw tmp = C * X (transformata kolumn), potem X = tmp * C^T -wierszy. i generalnie wiesrzy po kolumnach, bo w C++ ? wiersze sa w pamieci ciagle. Dla kazdego bloku 8x8 osobno. (autocomplete)
void dct_blocks(std::vector<float>& blocks, int nblocks) {
    const float* c = dct_matrix();
    // bloki sa niezalezne; tmp jest teraz wewnatrz petli, zeby kazdy watek mial wlasne
#pragma omp parallel for num_threads(g_threads) if (g_threads > 1)
    for (int b = 0; b < nblocks; b++) {
        float tmp[64];
        float* x = blocks.data() + static_cast<size_t>(b) * 64;
        for (int u = 0; u < 8; u++) {
            for (int j = 0; j < 8; j++) {
                float s = 0.0f;
                for (int k = 0; k < 8; k++) s += c[u * 8 + k] * x[k * 8 + j];
                tmp[u * 8 + j] = s;
            }
        }
        
        for (int u = 0; u < 8; u++) {
            for (int v = 0; v < 8; v++) {
                float s = 0.0f;
                for (int k = 0; k < 8; k++) s += tmp[u * 8 + k] * c[v * 8 + k];
                x[u * 8 + v] = s;
            }
        }
    }
}

//  z Wallac. W kazdym MCU bloki 0..3
// to Y/lum, bloki 4 i 5 to Cb i Cr (chrominancji).
void quantize(const std::vector<float>& blocks, const Layout& layout, const QuantTables& tables,
              std::vector<int16_t>& coef) {
    coef.resize(static_cast<size_t>(layout.blocks) * 64);
    // rozne bloki dla roznych watkow
#pragma omp parallel for num_threads(g_threads) if (g_threads > 1)
    for (int b = 0; b < layout.blocks; b++) {
        const uint8_t* q = (b % 6 < 4) ? tables.luma : tables.chroma;
        const float* in = blocks.data() + static_cast<size_t>(b) * 64;
        int16_t* out = coef.data() + static_cast<size_t>(b) * 64;
        for (int i = 0; i < 64; i++) out[i] = static_cast<int16_t>(std::lround(in[i] / q[i]));
    }
}

void zigzag(std::vector<int16_t>& coef, int nblocks) {
    // tmp wewnatrz petli, zeby kazdy watek mial wlasne
#pragma omp parallel for num_threads(g_threads) if (g_threads > 1)
    for (int b = 0; b < nblocks; b++) {
        int16_t tmp[64];
        int16_t* blk = coef.data() + static_cast<size_t>(b) * 64;
        for (int i = 0; i < 64; i++) tmp[i] = blk[i];
        for (int i = 0; i < 64; i++) blk[i] = tmp[kZigzag[i]];
    }
}

// i wlasnie zamiana DC kazdego bloku na roznice wzgledem poprzedniego bloku // ostatnie DC osobno dla Y (0), Cb (1) i Cr; na starcie 0
void dpcm_dc(std::vector<int16_t>& coef, const Layout& layout, int restart) {
    // dlugosc segmentu w MCU; bez restartow (restart = 0) caly obraz to jeden segment
    const int seg_len = restart > 0 ? restart : layout.mcus;
    // liczba segmentow (w gore); kazdy ma wlasne predyktory, wiec segmenty sa niezalezne od siebie
    const int segments = (layout.mcus + seg_len - 1) / seg_len;
    // segmenty rozdzielone miedzy watki; przy jednym segmencie nie ma czego rownoleglic
#pragma omp parallel for num_threads(g_threads) if (g_threads > 1 && segments > 1)
    for (int s = 0; s < segments; s++) {
        int prev[3] = {0, 0, 0};
        // zakres MCU tego segmentu: [first, last)
        const int first = s * seg_len;
        const int last = std::min(layout.mcus, first + seg_len);
        for (int m = first; m < last; m++) {
            for (int k = 0; k < 6; k++) {
                // w mcu 0-3 y, 4 Cb, 5 to Cr
                // (cztery bloki Y jednego MCU dziela jeden predyktor i ida po kolei)
                const int comp = k < 4 ? 0 : k - 3;
                
                int16_t* blk = coef.data() + (static_cast<size_t>(m) * 6 + k) * 64; // co 64 wspolczynnikow bloku, w tym DC na pozycji 0 / predyktorem jest roznica DC
                const int dc = blk[0];
                blk[0] = static_cast<int16_t>(dc - prev[comp]);
                prev[comp] = dc;
            }
        }
    }
}

// walace 7.1 z uzupelnieniem eob i 64 miejsca na blok (tyle symboli moze byc maksymalnie), bez zerowania: za counts[b] nic nie jest czytane
void rle(const int16_t* coef, int nblocks,
         std::vector<RleSymbol>& symbols, std::vector<uint8_t>& counts) {
    symbols.resize(static_cast<size_t>(nblocks) * 64);
    counts.resize(static_cast<size_t>(nblocks));
    // czas bloku zalezy od danych, wiec dynamiczny podzial iteracji (po 64 bloki)
#pragma omp parallel for schedule(dynamic, 64) num_threads(g_threads) if (g_threads > 1)
    for (int b = 0; b < nblocks; b++) {
        const int16_t* blk = coef + static_cast<size_t>(b) * 64;
        RleSymbol* out = symbols.data() + static_cast<size_t>(b) * 64;
        int n = 0;
        const int dc = blk[0];
        // 0 dla dc = 0, rs to samo SIZE (DC nie ma biegu zer), AMPlituda; n++
        const int dc_size = bit_size(dc);
        out[n++] = make_symbol(dc_size, dc_size, amplitude(dc, dc_size));
        int last = 63;
        while (last > 0 && blk[last] == 0) last--;
        int run = 0;


        for (int i = 1; i <= last; i++) {
            const int v = blk[i];
            if (v == 0) {
                run++;
                continue;
            }
            while (run > 15) {
                out[n++] = make_symbol(0xF0, 0, 0);
                run -= 16;
            }
            // SIZE niezerowego 
            const int size = bit_size(v);
            // symbol AC: gorne 4 bity rs to bieg zer, dolne 4 to SIZE (np. bieg 2, SIZE 3 daje rs = 0x23)
            out[n++] = make_symbol((run << 4) | size, size, amplitude(v, size));
            run = 0;
        }
        // jesli za ostatnim niezerowym AC sa jeszcze zera (last < 63), blok konczy EOB (rs = 0x00)
        if (last < 63) out[n++] = make_symbol(0x00, 0, 0);
        // zawsze < 64, liczba symboli bloku dlatego uit
        counts[static_cast<size_t>(b)] = static_cast<uint8_t>(n);
    }
}

void rle(const std::vector<int16_t>& coef, int nblocks,
         std::vector<RleSymbol>& symbols, std::vector<uint8_t>& counts) {
    rle(coef.data(), nblocks, symbols, counts);
}
}

