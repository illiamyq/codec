#include "me/me.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

namespace me {

namespace {

struct SadScalar {
#if defined(__GNUC__)
    __attribute__((optimize("no-tree-vectorize", "no-tree-slp-vectorize")))
#endif
    static uint32_t run(const uint8_t* a, const uint8_t* b, int stride) {
        uint32_t sum = 0;
        for (int y = 0; y < kBlock; y++) {
#if defined(_MSC_VER)
#pragma loop(no_vector)
#endif
            for (int x = 0; x < kBlock; x++) sum += static_cast<uint32_t>(std::abs(a[x] - b[x]));
            a += stride;
            b += stride;
        }
        return sum;
    }
};

struct SadAuto {
    static uint32_t run(const uint8_t* a, const uint8_t* b, int stride) {
        uint32_t sum = 0;
        for (int y = 0; y < kBlock; y++) {
            for (int x = 0; x < kBlock; x++) sum += static_cast<uint32_t>(std::abs(a[x] - b[x]));
            a += stride;
            b += stride;
        }
        return sum;
    }
};

__m128i load16(const uint8_t* p) {
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
}

uint32_t add_halves(__m128i v) {
    return static_cast<uint32_t>(_mm_cvtsi128_si32(v) + _mm_cvtsi128_si32(_mm_srli_si128(v, 8)));
}

struct SadSse2 {
    static uint32_t run(const uint8_t* a, const uint8_t* b, int stride) {
        __m128i sum = _mm_setzero_si128();
        for (int y = 0; y < kBlock; y++) {
            sum = _mm_add_epi64(sum, _mm_sad_epu8(load16(a), load16(b)));
            a += stride;
            b += stride;
        }
        return add_halves(sum);
    }
};

__m256i load2x16(const uint8_t* p, int stride) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(load16(p)), load16(p + stride), 1);
}

struct SadAvx2 {
    static uint32_t run(const uint8_t* a, const uint8_t* b, int stride) {
        __m256i sum = _mm256_setzero_si256();
        for (int y = 0; y < kBlock; y += 2) {
            sum = _mm256_add_epi64(sum, _mm256_sad_epu8(load2x16(a, stride), load2x16(b, stride)));
            a += 2 * stride;
            b += 2 * stride;
        }
        return add_halves(_mm_add_epi64(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1)));
    }
};

uint64_t candidate_key(uint32_t sad, int dx, int dy) {
    const uint64_t length = static_cast<uint64_t>(std::abs(dx) + std::abs(dy));
    return (static_cast<uint64_t>(sad) << 32) | (length << 20) |
           (static_cast<uint64_t>(dy + 512) << 10) | static_cast<uint64_t>(dx + 512);
}

template <class Sad>
uint64_t search_block(const Plane& ref, const Plane& curr, int bx, int by, int radius, MotionVector& out) {
    MotionVector best{};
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
            const uint32_t sad = Sad::run(block, row + dx, stride);
            const uint64_t key = candidate_key(sad, dx, dy);
            if (key < best_key) {
                best_key = key;
                best = MotionVector{static_cast<int16_t>(dx), static_cast<int16_t>(dy), sad};
            }
        }
    }
    out = best;
    return static_cast<uint64_t>(dx_max - dx_min + 1) * static_cast<uint64_t>(dy_max - dy_min + 1);
}

template <class Sad>
uint64_t search_frame(const Plane& ref, const Plane& curr, int radius, int threads, std::vector<MotionVector>& mv) {
    const int cols = curr.width / kBlock;
    const int blocks = cols * (curr.height / kBlock);
    mv.resize(static_cast<size_t>(blocks));
    long long candidates = 0;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 4) reduction(+ : candidates) if (threads > 1)
    for (int i = 0; i < blocks; i++) {
        candidates += static_cast<long long>(
            search_block<Sad>(ref, curr, (i % cols) * kBlock, (i / cols) * kBlock, radius, mv[i]));
    }
    return static_cast<uint64_t>(candidates);
}

}

uint64_t full_search(const Plane& ref, const Plane& curr, int radius, std::vector<MotionVector>& mv, int threads,
                     Simd simd) {
    switch (simd) {
    case Simd::Scalar:
        return search_frame<SadScalar>(ref, curr, radius, threads, mv);
    case Simd::Sse2:
        return search_frame<SadSse2>(ref, curr, radius, threads, mv);
    case Simd::Avx2:
        return search_frame<SadAvx2>(ref, curr, radius, threads, mv);
    default:
        return search_frame<SadAuto>(ref, curr, radius, threads, mv);
    }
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
