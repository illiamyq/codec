#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "cli.hpp"
#include "timing.hpp"
#include "video_io.hpp"

int main(int argc, char** argv) {
    Options opts;
    std::string error;
    if (!parse_args(argc, argv, opts, error)) {
        std::cerr << error << "\n" << usage();
        return 2;
    }

    VideoReader reader;
    if (!reader.open(opts.input, opts.width, opts.height, opts.fps, error)) {
        std::cerr << error << "\n";
        return 1;
    }
    const VideoInfo& info = reader.info();

    std::ofstream output(opts.output, std::ios::binary);
    if (!output) {
        std::cerr << "nie mozna utworzyc pliku: " << opts.output << "\n";
        return 1;
    }

    Frame frame;
    double read_ms = 0.0;
    uint64_t read_bytes = 0;
    int frames = 0;
    while (true) {
        Timer timer;
        const bool ok = reader.next(frame);
        const double elapsed = timer.elapsed_ms();
        if (!ok) break;
        read_ms += elapsed;
        read_bytes += frame.data.size();
        frames++;
    }
    if (frames == 0) {
        std::cerr << "brak klatek w pliku wejsciowym\n";
        return 1;
    }

    std::vector<StageRecord> records;
    records.push_back({"wczytanie", read_ms, read_bytes, "cpu", info.width, info.height, frames});

    const std::string json = to_json(records);
    if (opts.json_path.empty()) {
        std::cout << json;
    } else {
        std::ofstream json_file(opts.json_path);
        json_file << json;
    }
    return 0;
}