#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define ME_HD __host__ __device__
#else
#define ME_HD
#endif

namespace me {

constexpr int kBlock = 16;
constexpr uint32_t kSadUnset = 0xFFFFFFFFu;

struct MotionVector {
    int16_t dx;
    int16_t dy;
    uint32_t sad;
};
static_assert(sizeof(MotionVector) == 8, "MotionVector");

ME_HD inline int window_min(int pos, int radius) {
    return pos < radius ? -pos : -radius;
}

ME_HD inline int window_max(int pos, int size, int radius) {
    const int room = size - kBlock - pos;
    return room < radius ? room : radius;
}

ME_HD inline uint64_t candidate_key(uint32_t sad, int dx, int dy) {
    const uint64_t length = static_cast<uint64_t>((dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy));
    return (static_cast<uint64_t>(sad) << 32) | (length << 20) |
           (static_cast<uint64_t>(dy + 512) << 10) | static_cast<uint64_t>(dx + 512);
}

inline uint64_t candidate_count(int width, int height, int radius) {
    uint64_t nx = 0;
    uint64_t ny = 0;
    for (int x = 0; x < width; x += kBlock) nx += window_max(x, width, radius) - window_min(x, radius) + 1;
    for (int y = 0; y < height; y += kBlock) ny += window_max(y, height, radius) - window_min(y, radius) + 1;
    return nx * ny;
}

}
