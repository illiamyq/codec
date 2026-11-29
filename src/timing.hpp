#pragma once
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

struct StageRecord {
    std::string stage;
    double time_ms;
    uint64_t bytes;
    std::string device;
    int width;
    int height;
    int frames;
    int threads;
};

class Timer {
public:
    Timer() : start_(std::chrono::steady_clock::now()) {}

    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count();
    }

private:
    std::chrono::steady_clock::time_point start_;
};

std::string to_json(const std::vector<StageRecord>& records);