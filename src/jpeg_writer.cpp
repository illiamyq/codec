#include "jpeg_writer.hpp"
#include <algorithm>
#include "parallel.hpp"
namespace {

void put8(std::vector<uint8_t>& out, int v) {
    out.push_back(static_cast<uint8_t>(v));
}

void put16(std::vector<uint8_t>& out, int v) {
    put8(out, v >> 8);
    put8(out, v & 0xFF);
}

void put_marker(std::vector<uint8_t>& out, int code) {
    put8(out, 0xFF);
    put8(out, code);
}

void write_dqt(std::vector<uint8_t>& out, int id, const uint8_t* table) {
    put_marker(out, 0xDB);
    put16(out, 67);
    put8(out, id);
    for (int i = 0; i < 64; i++) put8(out, table[kZigzag[i]]);
}

void write_dht(std::vector<uint8_t>& out, bool ac, bool chroma) {
    const HuffSpec& spec = huff_spec(ac, chroma);
    put_marker(out, 0xC4);
    put16(out, 2 + 1 + 16 + spec.count);
    put8(out, ((ac ? 1 : 0) << 4) | (chroma ? 1 : 0));
    for (int i = 0; i < 16; i++) put8(out, spec.bits[i]);
    for (int i = 0; i < spec.count; i++) put8(out, spec.vals[i]);
}

}

void BitWriter::put(uint32_t bits, int count) {
    if (count == 0) return;
    acc_ = (acc_ << count) | (bits & ((1u << count) - 1));
    used_ += count;
    while (used_ >= 8) {
        const uint8_t byte = static_cast<uint8_t>(acc_ >> (used_ - 8));
        out_.push_back(byte);
        if (byte == 0xFF) out_.push_back(0x00);
        used_ -= 8;
    }
    acc_ &= (1u << used_) - 1;
}

void BitWriter::flush() {
    if (used_ > 0) put((1u << (8 - used_)) - 1, 8 - used_);
}

void BitWriter::marker(uint8_t code) {
    flush();
    out_.push_back(0xFF);
    out_.push_back(code);
}

void encode_block(BitWriter& writer, const RleSymbol* s, int count,
                  const HuffCode& dc, const HuffCode& ac) {
    writer.put(dc.code[s[0].rs], dc.length[s[0].rs]);
    writer.put(s[0].amp, s[0].size);
    for (int i = 1; i < count; i++) {
        writer.put(ac.code[s[i].rs], ac.length[s[i].rs]);
        writer.put(s[i].amp, s[i].size);
    }
}

void write_headers(std::vector<uint8_t>& out, const Layout& layout, const QuantTables& tables, int restart) {
    put_marker(out, 0xD8);

    put_marker(out, 0xE0);
    put16(out, 16);
    const uint8_t jfif[] = {'J', 'F', 'I', 'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0};
    out.insert(out.end(), jfif, jfif + sizeof(jfif));

    write_dqt(out, 0, tables.luma);
    write_dqt(out, 1, tables.chroma);

    put_marker(out, 0xC0);
    put16(out, 17);
    put8(out, 8);
    put16(out, layout.height);
    put16(out, layout.width);
    put8(out, 3);
    put8(out, 1);
    put8(out, 0x22);
    put8(out, 0);
    put8(out, 2);
    put8(out, 0x11);
    put8(out, 1);
    put8(out, 3);
    put8(out, 0x11);
    put8(out, 1);

    write_dht(out, false, false);
    write_dht(out, true, false);
    write_dht(out, false, true);
    write_dht(out, true, true);

    if (restart > 0) {
        put_marker(out, 0xDD);
        put16(out, 4);
        put16(out, restart);
    }

    put_marker(out, 0xDA);
    put16(out, 12);
    put8(out, 3);
    put8(out, 1);
    put8(out, 0x00);
    put8(out, 2);
    put8(out, 0x11);
    put8(out, 3);
    put8(out, 0x11);
    put8(out, 0);
    put8(out, 63);
    put8(out, 0);
}

namespace {

template <class BlockFn>
void encode_segments(std::vector<uint8_t>& out, const Layout& layout, int restart, BlockFn block) {
    const int seg_len = restart > 0 ? restart : layout.mcus;
    const int segments = (layout.mcus + seg_len - 1) / seg_len;
    std::vector<std::vector<uint8_t>> parts(static_cast<size_t>(segments));
#pragma omp parallel for schedule(dynamic) num_threads(g_threads) if (g_threads > 1 && segments > 1)
    for (int s = 0; s < segments; s++) {
        BitWriter writer(parts[static_cast<size_t>(s)]);
        const int first = s * seg_len;
        const int last = std::min(layout.mcus, first + seg_len);
        for (int m = first; m < last; m++) {
            for (int k = 0; k < 6; k++) {
                const bool chroma = k >= 4;
                const RleSymbol* syms;
                int count;
                block(static_cast<size_t>(m) * 6 + k, syms, count);
                encode_block(writer, syms, count, huff_code(false, chroma), huff_code(true, chroma));
            }
        }
        writer.flush();
    }
    for (int s = 0; s < segments; s++) {
        if (s > 0) {
            out.push_back(0xFF);
            out.push_back(static_cast<uint8_t>(0xD0 + ((s - 1) & 7)));
        }
        out.insert(out.end(), parts[static_cast<size_t>(s)].begin(), parts[static_cast<size_t>(s)].end());
    }
}

}

void encode_scan(std::vector<uint8_t>& out, const std::vector<RleSymbol>& symbols,
                 const std::vector<uint8_t>& counts, const Layout& layout, int restart) {
    encode_segments(out, layout, restart, [&](size_t b, const RleSymbol*& syms, int& count) {
        syms = symbols.data() + b * 64;
        count = counts[b];
    });
}

void encode_scan_compact(std::vector<uint8_t>& out, const RleSymbol* symbols, const int* offsets,
                         const Layout& layout, int restart) {
    encode_segments(out, layout, restart, [&](size_t b, const RleSymbol*& syms, int& count) {
        syms = symbols + offsets[b];
        count = offsets[b + 1] - offsets[b];
    });
}

void write_eoi(std::vector<uint8_t>& out) {
    put_marker(out, 0xD9);
}