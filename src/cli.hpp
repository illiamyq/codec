#pragma once
#include <string>

struct Options {
    std::string mode = "intra";
    std::string device = "cpu";
    std::string rle = "gpu";
    std::string input;
    std::string output;
    std::string json_path;
    int width = 0;
    int height = 0;
    int fps = 0;
    int quality = 90;
    int restart = -1;
    int threads = 0;
    int slots = 3;
    bool preload = false;
};

bool parse_args(int argc, char** argv, Options& opts, std::string& error);
std::string usage();