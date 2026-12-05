#include "me/me.hpp"
#include "me/me_gpu.hpp"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <omp.h>
#include "timing.hpp"
#include "video_io.hpp"

namespace {

struct MeOptions {
    std::string algo = "fs";
    std::string device = "cpu";
    std::string json_path;
    std::string pred_path;
    std::string res_path;
    std::string simd = "avx2";
    std::string kernel = "vsad";
    std::string ref;
    std::string curr;
    std::string output;
    int radius = 16;
    int threads = 0;
};

const char* kUsage =
    "uzycie: mycodec me [--algo fs|ds] [--radius N] [--device cpu|omp|cuda] [--threads N] [--simd scalar|auto|sse2|avx2] [--kernel global|shared|vsad] [--json plik] [--pred plik.y4m] [--res plik.y4m] ref.y4m curr.y4m out_mv.bin\n";

bool parse_int(const std::string& text, long low, long high, int& out) {
    char* end = nullptr;
    const long v = std::strtol(text.c_str(), &end, 10);
    if (text.empty() || *end != '\0' || v < low || v > high) return false;
    out = static_cast<int>(v);
    return true;
}

me::GpuKernel to_kernel(const std::string& name) {
    if (name == "global") return me::GpuKernel::Global;
    if (name == "shared") return me::GpuKernel::Shared;
    return me::GpuKernel::Vsad;
}

me::Simd to_simd(const std::string& name) {
    if (name == "scalar") return me::Simd::Scalar;
    if (name == "sse2") return me::Simd::Sse2;
    if (name == "avx2") return me::Simd::Avx2;
    return me::Simd::Auto;
}

bool parse(int argc, char** argv, MeOptions& o, std::string& error) {
    std::vector<std::string> positional;
    for (int i = 2; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg.rfind("--", 0) != 0) {
            positional.push_back(arg);
            continue;
        }
        if (arg != "--algo" && arg != "--radius" && arg != "--device" && arg != "--json" &&
            arg != "--pred" && arg != "--res" && arg != "--threads" && arg != "--simd" &&
            arg != "--kernel") {
            error = "nieznana opcja: " + arg;
            return false;
        }
        if (i + 1 >= argc) {
            error = "brak wartosci dla " + arg;
            return false;
        }
        const std::string value = argv[++i];
        if (arg == "--algo") {
            o.algo = value;
        } else if (arg == "--device") {
            o.device = value;
        } else if (arg == "--json") {
            o.json_path = value;
        } else if (arg == "--pred") {
            o.pred_path = value;
        } else if (arg == "--res") {
            o.res_path = value;
        } else if (arg == "--simd") {
            o.simd = value;
        } else if (arg == "--kernel") {
            o.kernel = value;
        } else if (arg == "--threads") {
            if (!parse_int(value, 1, 256, o.threads)) {
                error = "--threads musi byc liczba 1..256";
                return false;
            }
        } else if (!parse_int(value, 1, 128, o.radius)) {
            error = "--radius musi byc liczba 1..128";
            return false;
        }
    }
    if (o.algo != "fs") {
        error = "--algo: na razie tylko fs";
        return false;
    }
    if (o.device != "cpu" && o.device != "omp" && o.device != "cuda") {
        error = "--device musi byc: cpu, omp albo cuda";
        return false;
    }
    if (o.device != "omp" && o.threads != 0) {
        error = "--threads dotyczy tylko --device omp";
        return false;
    }
    if (o.simd != "scalar" && o.simd != "auto" && o.simd != "sse2" && o.simd != "avx2") {
        error = "--simd musi byc: scalar, auto, sse2 albo avx2";
        return false;
    }
    if (o.kernel != "global" && o.kernel != "shared" && o.kernel != "vsad") {
        error = "--kernel musi byc: global, shared albo vsad";
        return false;
    }
    if (positional.size() != 3) {
        error = "wymagane: ref.y4m curr.y4m out_mv.bin";
        return false;
    }
    o.ref = positional[0];
    o.curr = positional[1];
    o.output = positional[2];
    return true;
}

int fail(const std::string& message, int code = 1) {
    std::cerr << message << "\n";
    return code;
}

}

int run_me(int argc, char** argv) {
    MeOptions o;
    std::string error;
    if (!parse(argc, argv, o, error)) return fail(error + "\n" + kUsage, 2);

    const int threads = o.device == "omp" ? (o.threads > 0 ? o.threads : omp_get_max_threads()) : 1;
    const me::Simd simd = to_simd(o.simd);

    VideoReader ref_reader;
    VideoReader curr_reader;
    if (!ref_reader.open(o.ref, 0, 0, 0, error)) return fail(error);
    if (!curr_reader.open(o.curr, 0, 0, 0, error)) return fail(error);
    const int width = ref_reader.info().width;
    const int height = ref_reader.info().height;
    if (width != curr_reader.info().width || height != curr_reader.info().height) {
        return fail("rozne rozdzielczosci ref i curr");
    }

    std::ofstream out(o.output, std::ios::binary);
    if (!out) return fail("nie mozna utworzyc pliku: " + o.output);
    me::MvHeader header = me::make_header(width, height, o.radius, 0);
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));

    me::Stat read{"wczytanie"};
    me::Stat pad{"padding_y"};
    me::Stat init{"gpu_init"};
    me::Stat h2d{"h2d"};
    me::Stat search{"full_search"};
    me::Stat d2h{"d2h"};
    me::Stat comp{"kompensacja"};
    me::Stat resid{"residuum"};
    me::Stat quality{"psnr"};
    me::Stat baseline{"psnr_bez_me"};
    me::Stat preview{"zapis_podgladu"};
    me::Stat write{"zapis_mv"};
    me::Stat total{"calosc"};

    const VideoInfo& info_in = curr_reader.info();
    std::ofstream pred_out;
    std::ofstream res_out;
    if (!o.pred_path.empty()) {
        pred_out.open(o.pred_path, std::ios::binary);
        if (!pred_out) return fail("nie mozna utworzyc pliku: " + o.pred_path);
        me::write_y4m_header(pred_out, width, height, info_in.fps_num, info_in.fps_den);
    }
    if (!o.res_path.empty()) {
        res_out.open(o.res_path, std::ios::binary);
        if (!res_out) return fail("nie mozna utworzyc pliku: " + o.res_path);
        me::write_y4m_header(res_out, width, height, info_in.fps_num, info_in.fps_den);
    }

    Frame ref_frame;
    Frame curr_frame;
    me::Plane ref;
    me::Plane curr;
    me::Plane pred;
    me::Plane res_view;
    uint64_t sse_pred = 0;
    uint64_t sse_zero = 0;
    std::vector<int16_t> res;
    std::vector<me::MotionVector> mv;
    int frames = 0;
    const bool cuda = o.device == "cuda";
    std::unique_ptr<me::GpuSearch> gpu;
    if (cuda) {
        Timer t_init;
        try {
            gpu = std::make_unique<me::GpuSearch>(static_cast<int>(header.mb_cols) * me::kBlock,
                                                  static_cast<int>(header.mb_rows) * me::kBlock, o.radius,
                                                  to_kernel(o.kernel));
        } catch (const std::exception& e) {
            return fail(std::string("blad CUDA: ") + e.what());
        }
        init.time_ms = t_init.elapsed_ms();
    }
    Timer total_timer;
    while (true) {
        Timer t_read;
        const FrameReadStatus ref_status = ref_reader.next(ref_frame, error);
        if (ref_status == FrameReadStatus::error) return fail(error);
        const FrameReadStatus curr_status = curr_reader.next(curr_frame, error);
        if (curr_status == FrameReadStatus::error) return fail(error);
        if (ref_status != curr_status) return fail("rozna liczba klatek w ref i curr");
        if (ref_status == FrameReadStatus::end) break;
        read.time_ms += t_read.elapsed_ms();

        Timer t_pad;
        me::pad_luma(ref_frame.data.data(), width, height, ref);
        me::pad_luma(curr_frame.data.data(), width, height, curr);
        pad.time_ms += t_pad.elapsed_ms();

        if (cuda) {
            try {
                const me::GpuStageTimes t = gpu->run(ref, curr, mv);
                h2d.time_ms += t.h2d;
                search.time_ms += t.search;
                d2h.time_ms += t.d2h;
            } catch (const std::exception& e) {
                return fail(std::string("blad CUDA: ") + e.what());
            }
            search.candidates += me::candidate_count(curr.width, curr.height, o.radius);
        } else {
            Timer t_search;
            search.candidates += me::full_search(ref, curr, o.radius, mv, threads, simd);
            search.time_ms += t_search.elapsed_ms();
        }

        Timer t_comp;
        me::compensate(ref, mv, pred);
        comp.time_ms += t_comp.elapsed_ms();

        Timer t_resid;
        me::residual(curr, pred, res);
        resid.time_ms += t_resid.elapsed_ms();

        Timer t_quality;
        sse_pred += me::sse_region(curr.data.data(), curr.width, pred.data.data(), pred.width, width, height);
        quality.time_ms += t_quality.elapsed_ms();

        Timer t_baseline;
        sse_zero += me::sse_region(curr.data.data(), curr.width, ref.data.data(), ref.width, width, height);
        baseline.time_ms += t_baseline.elapsed_ms();

        if (pred_out.is_open() || res_out.is_open()) {
            Timer t_preview;
            if (pred_out.is_open()) me::write_y4m_luma(pred_out, pred, width, height);
            if (res_out.is_open()) {
                me::residual_to_luma(res, curr.width, curr.height, res_view);
                me::write_y4m_luma(res_out, res_view, width, height);
            }
            preview.time_ms += t_preview.elapsed_ms();
        }

        Timer t_write;
        out.write(reinterpret_cast<const char*>(mv.data()),
                  static_cast<std::streamsize>(mv.size() * sizeof(me::MotionVector)));
        write.time_ms += t_write.elapsed_ms();
        frames++;
    }
    if (frames == 0) return fail("brak klatek w pliku wejsciowym");

    header.frames = static_cast<uint32_t>(frames);
    out.seekp(0);
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));
    out.close();
    if (!out) return fail("blad zapisu: " + o.output);
    if (pred_out.is_open()) {
        pred_out.close();
        if (!pred_out) return fail("blad zapisu: " + o.pred_path);
    }
    if (res_out.is_open()) {
        res_out.close();
        if (!res_out) return fail("blad zapisu: " + o.res_path);
    }
    total.time_ms = total_timer.elapsed_ms();
    total.candidates = search.candidates;
    const uint64_t pixels = static_cast<uint64_t>(width) * height * frames;
    quality.psnr_y = me::psnr_from_sse(sse_pred, pixels);
    baseline.psnr_y = me::psnr_from_sse(sse_zero, pixels);
    total.psnr_y = quality.psnr_y;

    const me::RunInfo info{o.device, width, height, frames, cuda ? 0 : threads, cuda ? o.kernel : o.simd};
    std::vector<me::Stat> stats{read, pad};
    if (cuda) stats.insert(stats.end(), {init, h2d, search, d2h});
    else stats.push_back(search);
    stats.insert(stats.end(), {comp, resid, quality, baseline, preview, write, total});
    const std::string json = me::stats_json(stats, info);
    if (o.json_path.empty()) {
        std::cout << json;
    } else {
        std::ofstream file(o.json_path);
        file << json;
        if (!file) return fail("nie mozna zapisac: " + o.json_path);
    }
    return 0;
}
