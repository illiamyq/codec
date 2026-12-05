#include "me/me.hpp"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include "timing.hpp"
#include "video_io.hpp"

namespace {

struct MeOptions {
    std::string algo = "fs";
    std::string device = "cpu";
    std::string json_path;
    std::string ref;
    std::string curr;
    std::string output;
    int radius = 16;
};

const char* kUsage =
    "uzycie: mycodec me [--algo fs|ds] [--radius N] [--device cpu|omp|cuda] [--json plik] ref.y4m curr.y4m out_mv.bin\n";

bool parse(int argc, char** argv, MeOptions& o, std::string& error) {
    std::vector<std::string> positional;
    for (int i = 2; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg.rfind("--", 0) != 0) {
            positional.push_back(arg);
            continue;
        }
        if (arg != "--algo" && arg != "--radius" && arg != "--device" && arg != "--json") {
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
        } else {
            char* end = nullptr;
            const long r = std::strtol(value.c_str(), &end, 10);
            if (value.empty() || *end != '\0' || r < 1 || r > 128) {
                error = "--radius musi byc liczba 1..128";
                return false;
            }
            o.radius = static_cast<int>(r);
        }
    }
    if (o.algo != "fs") {
        error = "--algo: na razie tylko fs";
        return false;
    }
    if (o.device != "cpu") {
        error = "--device: na razie tylko cpu";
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
    me::Stat search{"full_search"};
    me::Stat comp{"kompensacja"};
    me::Stat resid{"residuum"};
    me::Stat write{"zapis_mv"};
    me::Stat total{"calosc"};

    Frame ref_frame;
    Frame curr_frame;
    me::Plane ref;
    me::Plane curr;
    me::Plane pred;
    std::vector<int16_t> res;
    std::vector<me::MotionVector> mv;
    int frames = 0;
    Timer total_timer;
    while (true) {
        Timer t_read;
        const bool has_ref = ref_reader.next(ref_frame);
        const bool has_curr = curr_reader.next(curr_frame);
        if (has_ref != has_curr) return fail("rozna liczba klatek w ref i curr");
        if (!has_ref) break;
        read.time_ms += t_read.elapsed_ms();

        Timer t_pad;
        me::pad_luma(ref_frame.data.data(), width, height, ref);
        me::pad_luma(curr_frame.data.data(), width, height, curr);
        pad.time_ms += t_pad.elapsed_ms();

        Timer t_search;
        search.candidates += me::full_search(ref, curr, o.radius, mv);
        search.time_ms += t_search.elapsed_ms();

        Timer t_comp;
        me::compensate(ref, mv, pred);
        comp.time_ms += t_comp.elapsed_ms();

        Timer t_resid;
        me::residual(curr, pred, res);
        resid.time_ms += t_resid.elapsed_ms();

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
    total.time_ms = total_timer.elapsed_ms();
    total.candidates = search.candidates;

    const me::RunInfo info{o.device, width, height, frames, 1};
    const std::string json = me::stats_json({read, pad, search, comp, resid, write, total}, info);
    if (o.json_path.empty()) {
        std::cout << json;
    } else {
        std::ofstream file(o.json_path);
        file << json;
        if (!file) return fail("nie mozna zapisac: " + o.json_path);
    }
    return 0;
}
