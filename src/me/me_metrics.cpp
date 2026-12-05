#include "me/me.hpp"
#include <cmath>
#include <limits>

namespace me {

uint64_t sse_region(const uint8_t* a, int stride_a, const uint8_t* b, int stride_b, int width, int height) {
    uint64_t sum = 0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            const int d = a[x] - b[x];
            sum += static_cast<uint64_t>(d * d);
        }
        a += stride_a;
        b += stride_b;
    }
    return sum;
}

double psnr_from_sse(uint64_t sse, uint64_t pixels) {
    if (sse == 0) return std::numeric_limits<double>::infinity();
    const double mse = static_cast<double>(sse) / static_cast<double>(pixels);
    return 10.0 * std::log10(255.0 * 255.0 / mse);
}

}
