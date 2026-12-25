#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "cli.hpp"
#include "gpu_pipeline.hpp"
#include "jpeg_writer.hpp"
#include "layout.hpp"
#include "nvtx_range.hpp"
#include "parallel.hpp"
#include "stages_cpu.hpp"
#include "tables.hpp"
#include "timing.hpp"
#include "video_io.hpp"
#include "me/me.hpp"
#include "pframe_cli.hpp"

namespace {

template <class F>
void timed(StageRecord& record, F&& body) {
    NvtxRange range(record.stage.c_str());
    Timer timer;
    body();
    record.time_ms += timer.elapsed_ms();
}

StageRecord make_record(const std::string& name, const VideoInfo& info, const std::string& device, int threads) {
    return StageRecord{name, 0.0, 0, device, info.width, info.height, 0, threads};
}

}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "me") {
        return run_me(argc, argv);
    }
    if (argc >= 2 && std::string(argv[1]) == "pframe") {
        return run_pframe(argc, argv);
    }
    Options opts;
    std::string error;
    if (!parse_args(argc, argv, opts, error)) {
        std::cerr << error << "\n" << usage();
        return 2;
    }
    const bool omp = opts.device == "omp";
    const bool cuda = opts.device == "cuda";
    const bool rle_gpu = cuda && opts.rle == "gpu";
    if (opts.device == "cpu" && opts.threads != 0) {
        std::cerr << "--threads dotyczy tylko --device omp lub cuda\n";
        return 2;
    }
    const int threads = (omp || cuda) ? (opts.threads > 0 ? opts.threads : omp_get_max_threads()) : 1;
    set_threads(threads);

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
    if (info.width > 65535 || info.height > 65535 || restart > 65535) {
        std::cerr << "rozdzielczosc i --restart musza byc <= 65535\n";
        return 1;
    }
    const QuantTables tables = make_quant_tables(opts.quality);

    std::ofstream output(opts.output, std::ios::binary);
    if (!output) {
        std::cerr << "nie mozna utworzyc pliku: " << opts.output << "\n";
        return 1;
    }

    const size_t frame_bytes = reader.frame_bytes();
    std::vector<std::vector<uint8_t>> store;
    size_t store_pos = 0;
    std::string read_error;
    if (opts.preload) {
        while (true) {
            std::vector<uint8_t> f(frame_bytes);
            const FrameReadStatus status = reader.next_into(f.data(), read_error);
            if (status == FrameReadStatus::end) break;
            if (status == FrameReadStatus::error) {
                std::cerr << read_error << "\n";
                return 1;
            }
            store.push_back(std::move(f));
        }
    }
    auto fetch = [&](uint8_t* dst) -> FrameReadStatus {
        NvtxRange range("wczytanie");
        if (opts.preload) {
            if (store_pos >= store.size()) return FrameReadStatus::end;
            std::memcpy(dst, store[store_pos++].data(), frame_bytes);
            return FrameReadStatus::frame;
        }
        return reader.next_into(dst, read_error);
    };

    const uint64_t plane_px = static_cast<uint64_t>(layout.pw) * layout.ph;
    const uint64_t chroma_px = static_cast<uint64_t>(layout.cw) * layout.ch;
    const uint64_t block_elems = static_cast<uint64_t>(layout.blocks) * 64;

    const std::string device = opts.device;
    const std::string stage_device = cuda ? "cuda" : device;
    const int stage_threads = cuda ? 0 : threads;
    const std::string cpu_device = (omp || cuda) ? "omp" : "cpu";
    StageRecord rec_read = make_record("wczytanie", info, "cpu", 1);
    StageRecord rec_h2d = make_record("h2d", info, "cuda", 0);
    StageRecord rec_color = make_record("kolor_ycbcr", info, stage_device, stage_threads);
    StageRecord rec_sub = make_record("podprobkowanie", info, stage_device, stage_threads);
    StageRecord rec_pad = make_record("padding", info, stage_device, stage_threads);
    StageRecord rec_split = make_record("bloki", info, stage_device, stage_threads);
    StageRecord rec_dct = make_record("dct", info, stage_device, stage_threads);
    StageRecord rec_quant = make_record("kwantyzacja", info, stage_device, stage_threads);
    StageRecord rec_zigzag = make_record("zigzag", info, stage_device, stage_threads);
    StageRecord rec_dpcm = make_record("dpcm", info, stage_device, stage_threads);
    StageRecord rec_rle = make_record("rle", info, rle_gpu ? "cuda" : cpu_device, rle_gpu ? 0 : threads);
    StageRecord rec_compact = make_record("kompakcja", info, "cuda", 0);
    StageRecord rec_d2h = make_record("d2h", info, "cuda", 0);
    StageRecord rec_head = make_record("naglowki_jpeg", info, "cpu", 1);
    StageRecord rec_huff = make_record("huffman", info, cpu_device, threads);
    StageRecord rec_write = make_record("zapis", info, "cpu", 1);
    StageRecord rec_total = make_record("calosc", info, device, threads);

    std::vector<uint8_t> y, cb, cr, cb_full, cr_full;
    std::vector<float> blocks;
    std::vector<int16_t> coef;
    std::vector<RleSymbol> symbols;
    std::vector<uint8_t> counts;
    std::vector<uint8_t> jpeg;
    int frames = 0;

    auto emit_jpeg = [&](auto&& scan) {
        timed(rec_head, [&] {
            jpeg.clear();
            write_headers(jpeg, layout, tables, restart);
        });
        const size_t head_size = jpeg.size();
        rec_head.bytes += head_size;

        timed(rec_huff, [&] {
            scan(jpeg);
            write_eoi(jpeg);
        });
        rec_huff.bytes += jpeg.size() - head_size;

        timed(rec_write, [&] {
            output.write(reinterpret_cast<const char*>(jpeg.data()), static_cast<std::streamsize>(jpeg.size()));
        });
        rec_write.bytes += jpeg.size();
        frames++;
    };

    auto finish_frame = [&](const int16_t* coef_ptr) {
        timed(rec_rle, [&] { cpu::rle(coef_ptr, layout.blocks, symbols, counts); });
        uint64_t used = 0;
        for (uint8_t c : counts) used += c;
        rec_rle.bytes += used * sizeof(RleSymbol);
        emit_jpeg([&](std::vector<uint8_t>& out) { encode_scan(out, symbols, counts, layout, restart); });
    };

    auto finish_compact = [&](const RleSymbol* syms, const int* offsets) {
        emit_jpeg([&](std::vector<uint8_t>& out) { encode_scan_compact(out, syms, offsets, layout, restart); });
    };

    auto add_gpu = [&](const GpuTimes& t, uint64_t used) {
        rec_h2d.time_ms += t.h2d;
        rec_h2d.bytes += frame_bytes;
        if (rgb) {
            rec_color.time_ms += t.color;
            rec_color.bytes += 3 * plane_px;
            rec_sub.time_ms += t.subsample;
            rec_sub.bytes += 2 * chroma_px;
        } else {
            rec_pad.time_ms += t.pad;
            rec_pad.bytes += plane_px + 2 * chroma_px;
        }
        rec_split.time_ms += t.split;
        rec_split.bytes += block_elems * sizeof(float);
        rec_dct.time_ms += t.dct;
        rec_dct.bytes += block_elems * sizeof(float);
        rec_quant.time_ms += t.quant;
        rec_quant.bytes += block_elems * sizeof(int16_t);
        rec_zigzag.time_ms += t.zigzag;
        rec_zigzag.bytes += block_elems * sizeof(int16_t);
        rec_dpcm.time_ms += t.dpcm;
        rec_dpcm.bytes += block_elems * sizeof(int16_t);
        rec_d2h.time_ms += t.d2h;
        if (rle_gpu) {
            rec_rle.time_ms += t.rle;
            rec_rle.bytes += used * sizeof(RleSymbol);
            rec_compact.time_ms += t.compact;
            rec_compact.bytes += used * sizeof(RleSymbol);
            rec_d2h.bytes += (static_cast<uint64_t>(layout.blocks) + 1) * sizeof(int) + used * sizeof(RleSymbol);
        } else {
            rec_d2h.bytes += block_elems * sizeof(int16_t);
        }
    };

    try {
        std::unique_ptr<GpuPipeline> gpu;
        if (cuda) {
            gpu = std::make_unique<GpuPipeline>(layout, rgb, frame_bytes, tables, restart, opts.slots, rle_gpu);
        }

        Timer total_timer;
        if (cuda) {
            std::deque<int> inflight;
            int next_slot = 0;
            bool eof = false;
            bool read_failed = false;
            while (true) {
                if (!eof && static_cast<int>(inflight.size()) < opts.slots) {
                    const int slot = next_slot;
                    Timer read_timer;
                    const FrameReadStatus status = fetch(gpu->input(slot));
                    const double read_elapsed = read_timer.elapsed_ms();
                    if (status == FrameReadStatus::end) {
                        eof = true;
                        continue;
                    }
                    if (status == FrameReadStatus::error) {
                        std::cerr << read_error << "\n";
                        eof = true;
                        read_failed = true;
                        continue;
                    }
                    rec_read.time_ms += read_elapsed;
                    rec_read.bytes += frame_bytes;
                    {
                        NvtxRange range("submit");
                        gpu->submit(slot);
                    }
                    inflight.push_back(slot);
                    next_slot = (slot + 1) % opts.slots;
                    continue;
                }
                if (inflight.empty()) break;
                const int slot = inflight.front();
                inflight.pop_front();
                {
                    NvtxRange range("wait");
                    gpu->wait(slot);
                }
                if (rle_gpu) {
                    const int* offsets = gpu->offsets(slot);
                    const uint64_t used = static_cast<uint64_t>(offsets[layout.blocks]);
                    add_gpu(gpu->times(slot), used);
                    finish_compact(gpu->symbols(slot), offsets);
                } else {
                    add_gpu(gpu->times(slot), 0);
                    finish_frame(gpu->coefficients(slot));
                }
            }
            if (read_failed) return 1;
        } else {
            Frame frame;
            frame.data.resize(frame_bytes);
            while (true) {
                Timer read_timer;
                const FrameReadStatus status = fetch(frame.data.data());
                const double read_elapsed = read_timer.elapsed_ms();
                if (status == FrameReadStatus::end) break;
                if (status == FrameReadStatus::error) {
                    std::cerr << read_error << "\n";
                    return 1;
                }
                rec_read.time_ms += read_elapsed;
                rec_read.bytes += frame_bytes;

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

                finish_frame(coef.data());
            }
        }
        rec_total.time_ms = total_timer.elapsed_ms();
    } catch (const std::exception& e) {
        std::cerr << "blad: " << e.what() << "\n";
        return 1;
    }
    output.close();
    if (frames == 0) {
        std::cerr << "brak klatek w pliku wejsciowym\n";
        return 1;
    }
    rec_total.bytes = rec_write.bytes;

    std::vector<StageRecord> records;
    records.push_back(rec_read);
    if (cuda) records.push_back(rec_h2d);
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
    if (rle_gpu) {
        records.push_back(rec_rle);
        records.push_back(rec_compact);
    }
    if (cuda) records.push_back(rec_d2h);
    if (!rle_gpu) records.push_back(rec_rle);
    records.push_back(rec_head);
    records.push_back(rec_huff);
    records.push_back(rec_write);
    records.push_back(rec_total);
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