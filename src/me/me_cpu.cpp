#include "me/me.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace me {

namespace {

uint64_t candidate_key(uint32_t sad, int dx, int dy) {
    const uint64_t length = static_cast<uint64_t>(std::abs(dx) + std::abs(dy));
    return (static_cast<uint64_t>(sad) << 32) | (length << 20) |
           (static_cast<uint64_t>(dy + 512) << 10) | static_cast<uint64_t>(dx + 512);
}

uint64_t search_block(const Plane& ref, const Plane& curr, int bx, int by, int radius, MotionVector& best) {
    const int stride = curr.width;
    const int dx_min = std::max(-radius, -bx);
    const int dx_max = std::min(radius, ref.width - kBlock - bx);
    const int dy_min = std::max(-radius, -by);
    const int dy_max = std::min(radius, ref.height - kBlock - by);
    const uint8_t* block = curr.data.data() + static_cast<size_t>(by) * stride + bx;
    uint64_t best_key = ~0ull;
    for (int dy = dy_min; dy <= dy_max; dy++) {
        const uint8_t* row = ref.data.data() + static_cast<size_t>(by + dy) * stride + bx;
        for (int dx = dx_min; dx <= dx_max; dx++) {
            const uint32_t sad = sad_block(block, row + dx, stride);
            const uint64_t key = candidate_key(sad, dx, dy);
            if (key < best_key) {
                best_key = key;
                best = MotionVector{static_cast<int16_t>(dx), static_cast<int16_t>(dy), sad};
            }
        }
    }
    return static_cast<uint64_t>(dx_max - dx_min + 1) * static_cast<uint64_t>(dy_max - dy_min + 1);
}

}

uint32_t sad_block(const uint8_t* a, const uint8_t* b, int stride) {
    uint32_t sum = 0;
    for (int y = 0; y < kBlock; y++) {
        for (int x = 0; x < kBlock; x++) sum += static_cast<uint32_t>(std::abs(a[x] - b[x]));
        a += stride;
        b += stride;
    }
    return sum;
}

uint64_t full_search(const Plane& ref, const Plane& curr, int radius, std::vector<MotionVector>& mv) {
    const int cols = curr.width / kBlock;
    const int rows = curr.height / kBlock;
    mv.resize(static_cast<size_t>(cols) * rows);
    uint64_t candidates = 0;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            candidates += search_block(ref, curr, c * kBlock, r * kBlock, radius, mv[static_cast<size_t>(r) * cols + c]);
        }
    }
    return candidates;
}

void compensate(const Plane& ref, const std::vector<MotionVector>& mv, Plane& pred) {
    pred.width = ref.width;
    pred.height = ref.height;
    pred.data.resize(ref.data.size());
    const int stride = ref.width;
    const int cols = ref.width / kBlock;
    for (size_t i = 0; i < mv.size(); i++) {
        const int bx = static_cast<int>(i % cols) * kBlock;
        const int by = static_cast<int>(i / cols) * kBlock;
        for (int y = 0; y < kBlock; y++) {
            std::memcpy(pred.data.data() + static_cast<size_t>(by + y) * stride + bx,
                        ref.data.data() + static_cast<size_t>(by + mv[i].dy + y) * stride + bx + mv[i].dx, kBlock);
        }
    }
}

void residual(const Plane& curr, const Plane& pred, std::vector<int16_t>& res) {
    res.resize(curr.data.size());
    for (size_t i = 0; i < res.size(); i++) res[i] = static_cast<int16_t>(curr.data[i] - pred.data[i]);
}

}
