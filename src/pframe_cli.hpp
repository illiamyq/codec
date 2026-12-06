#pragma once

#include <filesystem>

namespace pframe {

struct Config {
    std::filesystem::path input_path;
    std::filesystem::path output_dir;
    int quality = 90;
    int radius = 16;
};

struct Result {
    int frames = 0;
    int p_frames = 0;
    std::filesystem::path output_dir;
};

Result encode_gop(const Config& config);

}

int run_pframe(int argc, char** argv);
