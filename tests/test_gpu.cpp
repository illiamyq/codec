#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>
#include "gpu_pipeline.hpp"
#include "layout.hpp"
#include "parallel.hpp"
#include "stages_cpu.hpp"
#include "tables.hpp"

namespace {

int failures = 0;

struct Case {
    const char* name;
    int width;
    int height;
    bool rgb;
    int restart;
};

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s >> 8;
}

std::vector<uint8_t> make_frame(const Layout& layout, bool rgb, uint32_t seed) {
    const int w = layout.width;
    const int h = layout.height;
    uint32_t s = seed;
    if (rgb) {
        std::vector<uint8_t> f(static_cast<size_t>(w) * h * 3);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                uint8_t* p = f.data() + (static_cast<size_t>(y) * w + x) * 3;
                const int n = static_cast<int>(lcg(s) % 32);
                p[0] = static_cast<uint8_t>((x * 7 + y * 3 + n) & 255);
                p[1] = static_cast<uint8_t>(((x ^ y) * 5) & 255);
                p[2] = static_cast<uint8_t>(((x * y) / 4 + n) & 255);
                if (x < 6 && y < 6) { p[0] = 255; p[1] = 0; p[2] = 0; }
                if (x >= w - 6 && y < 6) { p[0] = 255; p[1] = 255; p[2] = 255; }
                if (x < 6 && y >= h - 6) { p[0] = 0; p[1] = 0; p[2] = 0; }
                if (x >= w - 6 && y >= h - 6) { p[0] = 0; p[1] = 0; p[2] = 255; }
            }
        }
        return f;
    }
    const size_t cw0 = static_cast<size_t>(w + 1) / 2;
    const size_t ch0 = static_cast<size_t>(h + 1) / 2;
    std::vector<uint8_t> f(static_cast<size_t>(w) * h + 2 * cw0 * ch0);
    for (uint8_t& v : f) v = static_cast<uint8_t>(lcg(s) & 255);
    return f;
}

void report(const char* name, const char* label, bool ok, const char* detail) {
    std::printf("%s: %s: %s%s\n", ok ? "OK" : "BLAD", name, label, detail);
    if (!ok) failures++;
}

template <class T>
void check_exact(const char* name, const char* label, const std::vector<T>& a, const std::vector<T>& b) {
    size_t diffs = 0;
    if (a.size() != b.size()) {
        diffs = a.size() + b.size() + 1;
    } else {
        for (size_t i = 0; i < a.size(); i++) {
            if (a[i] != b[i]) diffs++;
        }
    }
    char detail[64] = "";
    if (diffs != 0) std::snprintf(detail, sizeof(detail), " (%zu roznic)", diffs);
    report(name, label, diffs == 0, detail);
}

void check_float(const char* name, const char* label, const std::vector<float>& a,
                 const std::vector<float>& b, double tolerance) {
    double max_diff = a.size() == b.size() ? 0.0 : 1e30;
    if (a.size() == b.size()) {
        for (size_t i = 0; i < a.size(); i++) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        }
    }
    char detail[64];
    std::snprintf(detail, sizeof(detail), " (max roznica %g)", max_diff);
    report(name, label, max_diff <= tolerance, detail);
}

void run_case(const Case& c) {
    const Layout layout = make_layout(c.width, c.height);
    const int restart = c.restart < 0 ? layout.mcu_cols : c.restart;
    const QuantTables tables = make_quant_tables(75);
    const std::vector<uint8_t> frame = make_frame(layout, c.rgb, 12345u);
    set_threads(1);

    std::vector<uint8_t> y, cb, cr, cb_full, cr_full;
    std::vector<float> blocks, blocks_split;
    std::vector<int16_t> coef, coef_q, coef_z;
    if (c.rgb) {
        cpu::rgb_to_ycbcr(frame.data(), layout, y, cb_full, cr_full);
        cpu::subsample_420(cb_full, cr_full, layout, cb, cr);
    } else {
        cpu::pad_yuv420(frame.data(), layout, y, cb, cr);
    }
    cpu::split_blocks(y, cb, cr, layout, blocks);
    blocks_split = blocks;
    cpu::dct_blocks(blocks, layout.blocks);
    cpu::quantize(blocks, layout, tables, coef);
    coef_q = coef;
    cpu::zigzag(coef, layout.blocks);
    coef_z = coef;
    cpu::dpcm_dc(coef, layout, restart);

    GpuPipeline gpu(layout, c.rgb, frame.size(), tables, restart);
    gpu.upload(frame.data(), frame.size());

    std::vector<uint8_t> gy, gcb, gcr, gcb_full, gcr_full;
    if (c.rgb) {
        gpu.color();
        gpu.read_color(gy, gcb_full, gcr_full);
        check_exact(c.name, "kolor: Y", gy, y);
        check_exact(c.name, "kolor: Cb (pelna rozdzielczosc)", gcb_full, cb_full);
        check_exact(c.name, "kolor: Cr (pelna rozdzielczosc)", gcr_full, cr_full);
        gpu.subsample();
    } else {
        gpu.pad();
    }
    gpu.read_planes(gy, gcb, gcr);
    check_exact(c.name, "plaszczyzna Y", gy, y);
    check_exact(c.name, "plaszczyzna Cb", gcb, cb);
    check_exact(c.name, "plaszczyzna Cr", gcr, cr);

    std::vector<float> gblocks;
    gpu.split_blocks();
    gpu.read_blocks(gblocks);
    check_float(c.name, "bloki po podziale", gblocks, blocks_split, 0.0);

    gpu.dct();
    gpu.read_blocks(gblocks);
    check_float(c.name, "bloki po DCT", gblocks, blocks, 1e-3);

    std::vector<int16_t> gcoef;
    gpu.quantize();
    gpu.read_quant(gcoef);
    check_exact(c.name, "po kwantyzacji", gcoef, coef_q);

    gpu.zigzag();
    gpu.download_coef(gcoef);
    check_exact(c.name, "po zigzagu", gcoef, coef_z);

    gpu.dpcm();
    gpu.download_coef(gcoef);
    check_exact(c.name, "po DPCM", gcoef, coef);
}

std::vector<int16_t> cpu_final(const Layout& layout, bool rgb, const std::vector<uint8_t>& frame,
                               const QuantTables& tables, int restart) {
    std::vector<uint8_t> y, cb, cr, cb_full, cr_full;
    std::vector<float> blocks;
    std::vector<int16_t> coef;
    if (rgb) {
        cpu::rgb_to_ycbcr(frame.data(), layout, y, cb_full, cr_full);
        cpu::subsample_420(cb_full, cr_full, layout, cb, cr);
    } else {
        cpu::pad_yuv420(frame.data(), layout, y, cb, cr);
    }
    cpu::split_blocks(y, cb, cr, layout, blocks);
    cpu::dct_blocks(blocks, layout.blocks);
    cpu::quantize(blocks, layout, tables, coef);
    cpu::zigzag(coef, layout.blocks);
    cpu::dpcm_dc(coef, layout, restart);
    return coef;
}

void run_async_case(const Case& c) {
    const Layout layout = make_layout(c.width, c.height);
    const int restart = c.restart < 0 ? layout.mcu_cols : c.restart;
    const QuantTables tables = make_quant_tables(75);
    set_threads(1);
    const int slots = 3;
    const int total = 8;
    std::vector<std::vector<uint8_t>> frames;
    std::vector<std::vector<int16_t>> want;
    for (int i = 0; i < total; i++) {
        frames.push_back(make_frame(layout, c.rgb, 100u + static_cast<uint32_t>(i)));
        want.push_back(cpu_final(layout, c.rgb, frames.back(), tables, restart));
    }
    GpuPipeline gpu(layout, c.rgb, frames[0].size(), tables, restart, slots);
    auto consume = [&](int index) {
        const int slot = index % slots;
        gpu.wait(slot);
        const int16_t* p = gpu.coefficients(slot);
        const std::vector<int16_t> got(p, p + static_cast<size_t>(layout.blocks) * 64);
        char label[64];
        std::snprintf(label, sizeof(label), "potok asynchroniczny, klatka %d", index);
        check_exact(c.name, label, got, want[static_cast<size_t>(index)]);
    };
    for (int f = 0; f < total; f++) {
        if (f >= slots) consume(f - slots);
        const int slot = f % slots;
        std::copy(frames[static_cast<size_t>(f)].begin(), frames[static_cast<size_t>(f)].end(), gpu.input(slot));
        gpu.submit(slot);
    }
    for (int f = total - slots; f < total; f++) consume(f);
}
bool same_symbol(const RleSymbol& a, const RleSymbol& b) {
    return a.rs == b.rs && a.size == b.size && a.amp == b.amp;
}

void run_rle_case(const Case& c) {
    const Layout layout = make_layout(c.width, c.height);
    const int restart = c.restart < 0 ? layout.mcu_cols : c.restart;
    const QuantTables tables = make_quant_tables(75);
    set_threads(1);
    const std::vector<uint8_t> frame = make_frame(layout, c.rgb, 777u);
    const std::vector<int16_t> coef = cpu_final(layout, c.rgb, frame, tables, restart);
    std::vector<RleSymbol> want_symbols;
    std::vector<uint8_t> want_counts;
    cpu::rle(coef, layout.blocks, want_symbols, want_counts);

    GpuPipeline gpu(layout, c.rgb, frame.size(), tables, restart, 1, true);
    gpu.upload(frame.data(), frame.size());
    if (c.rgb) {
        gpu.color();
        gpu.subsample();
    } else {
        gpu.pad();
    }
    gpu.split_blocks();
    gpu.dct();
    gpu.quantize();
    gpu.zigzag();
    gpu.dpcm();
    gpu.rle();

    std::vector<RleSymbol> fixed;
    std::vector<int> counts;
    gpu.read_rle_fixed(fixed, counts);
    bool counts_ok = counts.size() == want_counts.size();
    for (size_t b = 0; counts_ok && b < counts.size(); b++) {
        if (counts[b] != want_counts[b]) counts_ok = false;
    }
    bool symbols_ok = counts_ok;
    for (size_t b = 0; symbols_ok && b < counts.size(); b++) {
        for (int i = 0; i < counts[b]; i++) {
            if (!same_symbol(fixed[b * 64 + i], want_symbols[b * 64 + i])) symbols_ok = false;
        }
    }
    report(c.name, "RLE na GPU: liczby symboli", counts_ok, "");
    report(c.name, "RLE na GPU: symbole", symbols_ok, "");

    gpu.compact();
    std::vector<RleSymbol> compact;
    std::vector<int> offsets;
    gpu.read_compact(compact, offsets);
    bool offsets_ok = offsets.size() == want_counts.size() + 1;
    int expected = 0;
    for (size_t b = 0; offsets_ok && b < want_counts.size(); b++) {
        if (offsets[b] != expected) offsets_ok = false;
        expected += want_counts[b];
    }
    offsets_ok = offsets_ok && offsets.back() == expected && compact.size() == static_cast<size_t>(expected);
    bool compact_ok = offsets_ok;
    for (size_t b = 0; compact_ok && b < want_counts.size(); b++) {
        for (int i = 0; i < want_counts[b]; i++) {
            if (!same_symbol(compact[static_cast<size_t>(offsets[b]) + i], want_symbols[b * 64 + i])) compact_ok = false;
        }
    }
    report(c.name, "kompaktowanie: offsety", offsets_ok, "");
    report(c.name, "kompaktowanie: symbole", compact_ok, "");
}
}

int main() {
    const Case cases[] = {
        {"rgb_70x50", 70, 50, true, -1},
        {"rgb_130x97_restart3", 130, 97, true, 3},
        {"rgb_64x48_restart0", 64, 48, true, 0},
        {"yuv_70x50", 70, 50, false, -1},
        {"yuv_131x99_restart5", 131, 99, false, 5},
    };
    for (const Case& c : cases) {
        try {
            run_case(c);
            run_async_case(c);
            run_rle_case(c);
        } catch (const std::exception& e) {
            std::printf("BLAD: %s: wyjatek: %s\n", c.name, e.what());
            failures++;
        }
    }
    std::printf(failures == 0 ? "WSZYSTKIE TESTY OK\n" : "BLEDY: %d\n", failures);
    return failures == 0 ? 0 : 1;
}