#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "cli.hpp"
#include "layout.hpp"
#include "stages_cpu.hpp"
#include "tables.hpp"
#include "timing.hpp"
#include "video_io.hpp"

namespace {

template <class F>
void timed(StageRecord& record, F&& body) {
    Timer timer;
    body();
    record.time_ms += timer.elapsed_ms();
}

StageRecord make_record(const std::string& name, const VideoInfo& info) {
    return StageRecord{name, 0.0, 0, "cpu", info.width, info.height, 0};
}

}

int main(int argc, char** argv) {
    Options opts;
    std::string error;
    if (!parse_args(argc, argv, opts, error)) {
        std::cerr << error << "\n" << usage();
        return 2;
    }
    if (opts.device != "cpu") {
        std::cerr << "urzadzenie " << opts.device << " bedzie dodane w kolejnych krokach\n";
        return 3;
    }

    VideoReader reader;
    if (!reader.open(opts.input, opts.width, opts.height, opts.fps, error)) {
        std::cerr << error << "\n";
        return 1;
    }
    const VideoInfo& info = reader.info();
    if (info.format == PixelFormat::YUV444) {
        std::cerr << "Y4M 4:4:4 nie jest obslugiwany, uzyj 4:2:0 albo surowego RGB24\n";
        return 1;
    }
    const bool rgb = info.format == PixelFormat::RGB24;
    const Layout layout = make_layout(info.width, info.height);
    const int restart = opts.restart < 0 ? layout.mcu_cols : opts.restart;
    const QuantTables tables = make_quant_tables(opts.quality);

    std::ofstream output(opts.output, std::ios::binary);
    if (!output) {
        std::cerr << "nie mozna utworzyc pliku: " << opts.output << "\n";
        return 1;
    }

    StageRecord rec_read = make_record("wczytanie", info);
    StageRecord rec_color = make_record("kolor_ycbcr", info);
    StageRecord rec_sub = make_record("podprobkowanie", info);
    StageRecord rec_pad = make_record("padding", info);
    StageRecord rec_split = make_record("bloki", info);
    StageRecord rec_dct = make_record("dct", info);
    StageRecord rec_quant = make_record("kwantyzacja", info);
    StageRecord rec_zigzag = make_record("zigzag", info);
    StageRecord rec_dpcm = make_record("dpcm", info);
    StageRecord rec_rle = make_record("rle", info);

    Frame frame;
    std::vector<uint8_t> y, cb, cr, cb_full, cr_full;
    std::vector<float> blocks;
    std::vector<int16_t> coef;
    std::vector<RleSymbol> symbols;
    std::vector<uint8_t> counts;
    int frames = 0;

    while (true) {
        Timer read_timer;
        const bool ok = reader.next(frame);
        const double read_elapsed = read_timer.elapsed_ms();
        if (!ok) break;
        rec_read.time_ms += read_elapsed;
        rec_read.bytes += frame.data.size();

        if (rgb) {
            timed(rec_color, [&] { cpu::rgb_to_ycbcr(frame.data.data(), layout, y, cb_full, cr_full); });
            rec_color.bytes += y.size() + cb_full.size() + cr_full.size();
            timed(rec_sub, [&] { cpu::subsample_420(cb_full, cr_full, layout, cb, cr); });
            rec_sub.bytes += cb.size() + cr.size();
        } else {
            timed(rec_pad, [&] { cpu::pad_yuv420(frame.data.data(), layout, y, cb, cr); });
            rec_pad.bytes += y.size() + cb.size() + cr.size();
        }

        timed(rec_split, [&] { cpu::split_blocks(y, cb, cr, layout, blocks); });
        rec_split.bytes += blocks.size() * sizeof(float);

        timed(rec_dct, [&] { cpu::dct_blocks(blocks, layout.blocks); });
        rec_dct.bytes += blocks.size() * sizeof(float);

        timed(rec_quant, [&] { cpu::quantize(blocks, layout, tables, coef); });
        rec_quant.bytes += coef.size() * sizeof(int16_t);

        timed(rec_zigzag, [&] { cpu::zigzag(coef, layout.blocks); });
        rec_zigzag.bytes += coef.size() * sizeof(int16_t);

        timed(rec_dpcm, [&] { cpu::dpcm_dc(coef, layout, restart); });
        rec_dpcm.bytes += coef.size() * sizeof(int16_t);

        timed(rec_rle, [&] { cpu::rle(coef, layout.blocks, symbols, counts); });
        uint64_t used = 0;
        for (uint8_t c : counts) used += c;
        rec_rle.bytes += used * sizeof(RleSymbol);

        frames++;
    }
    if (frames == 0) {
        std::cerr << "brak klatek w pliku wejsciowym\n";
        return 1;
    }

    std::vector<StageRecord> records;
    records.push_back(rec_read);
    if (rgb) {
        records.push_back(rec_color);
        records.push_back(rec_sub);
    } else {
        records.push_back(rec_pad);
    }
    records.push_back(rec_split);
    records.push_back(rec_dct);
    records.push_back(rec_quant);
    records.push_back(rec_zigzag);
    records.push_back(rec_dpcm);
    records.push_back(rec_rle);
    for (StageRecord& r : records) r.frames = frames;

    const std::string json = to_json(records);
    if (opts.json_path.empty()) {
        std::cout << json;
    } else {
        std::ofstream json_file(opts.json_path);
        json_file << json;
    }
    return 0;
}