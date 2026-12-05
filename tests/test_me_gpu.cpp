#include <exception>
#include <iostream>
#include <random>
#include <string>
#include "me/me_gpu.hpp"

namespace {

me::Plane noise(int width, int height, unsigned seed, unsigned mask) {
    std::mt19937 gen(seed);
    me::Plane p{width, height, std::vector<uint8_t>(static_cast<size_t>(width) * height)};
    for (uint8_t& v : p.data) v = static_cast<uint8_t>(gen() & mask);
    return p;
}

bool matches(int width, int height, int radius, unsigned mask) {
    me::GpuSearch gpu(width, height, radius);
    std::vector<me::MotionVector> expected;
    std::vector<me::MotionVector> got;
    for (unsigned pass = 0; pass < 3; pass++) {
        const me::Plane ref = noise(width, height, 10 + pass, mask);
        const me::Plane curr = noise(width, height, 20 + pass, mask);
        me::full_search(ref, curr, radius, expected);
        gpu.run(ref, curr, got);
        if (got.size() != expected.size()) return false;
        for (size_t i = 0; i < got.size(); i++) {
            if (got[i].dx != expected[i].dx || got[i].dy != expected[i].dy || got[i].sad != expected[i].sad) return false;
        }
    }
    return true;
}

}

int main() {
    struct Case {
        int width;
        int height;
        int radius;
        unsigned mask;
    };
    const Case cases[] = {{16, 16, 8, 255},   {80, 64, 1, 255},  {80, 64, 8, 255},  {640, 368, 16, 255},
                          {176, 144, 32, 255}, {176, 144, 16, 1}, {176, 144, 16, 0}, {1040, 32, 64, 255}};
    int failures = 0;
    try {
        for (const Case& c : cases) {
            const bool ok = matches(c.width, c.height, c.radius, c.mask);
            std::cout << (ok ? "OK: " : "BLAD: ") << "gpu = cpu " << c.width << "x" << c.height << " R=" << c.radius
                      << " maska=" << c.mask << "\n";
            if (!ok) failures++;
        }
    } catch (const std::exception& e) {
        std::cerr << "blad CUDA: " << e.what() << "\n";
        return 100;
    }
    return failures;
}
