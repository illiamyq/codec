#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include "me/me.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    std::cout << (ok ? "OK: " : "BLAD: ") << name << "\n";
    if (!ok) failures++;
}

me::Plane noise(int width, int height, unsigned seed) {
    std::mt19937 gen(seed);
    me::Plane p{width, height, std::vector<uint8_t>(static_cast<size_t>(width) * height)};
    for (uint8_t& v : p.data) v = static_cast<uint8_t>(gen() & 255u);
    return p;
}

bool minimal_sad(const me::Plane& ref, const me::Plane& curr, int radius, const std::vector<me::MotionVector>& mv) {
    const int w = curr.width;
    const int cols = w / 16;
    for (size_t i = 0; i < mv.size(); i++) {
        const int bx = static_cast<int>(i % cols) * 16;
        const int by = static_cast<int>(i / cols) * 16;
        uint32_t lowest = me::kSadUnset;
        uint32_t chosen = me::kSadUnset;
        for (int x = 0; x <= w - 16; x++) {
            for (int y = 0; y <= curr.height - 16; y++) {
                if (std::abs(x - bx) > radius || std::abs(y - by) > radius) continue;
                uint32_t sad = 0;
                for (int k = 0; k < 256; k++) {
                    const int a = curr.data[static_cast<size_t>(by + k / 16) * w + bx + k % 16];
                    const int b = ref.data[static_cast<size_t>(y + k / 16) * w + x + k % 16];
                    sad += static_cast<uint32_t>(std::abs(a - b));
                }
                if (sad < lowest) lowest = sad;
                if (x - bx == mv[i].dx && y - by == mv[i].dy) chosen = sad;
            }
        }
        if (mv[i].sad != lowest || chosen != lowest) return false;
    }
    return true;
}

}

bool recovers_shift(int sx, int sy) {
    const int w = 96;
    const int h = 80;
    const me::Plane ref = noise(w, h, 3);
    me::Plane curr = ref;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            const int rx = std::min(w - 1, std::max(0, x + sx));
            const int ry = std::min(h - 1, std::max(0, y + sy));
            curr.data[static_cast<size_t>(y) * w + x] = ref.data[static_cast<size_t>(ry) * w + rx];
        }
    }
    std::vector<me::MotionVector> mv;
    me::full_search(ref, curr, 8, mv);
    int tested = 0;
    for (size_t i = 0; i < mv.size(); i++) {
        const int bx = static_cast<int>(i % (w / 16)) * 16;
        const int by = static_cast<int>(i / (w / 16)) * 16;
        if (bx + sx < 0 || bx + sx > w - 16 || by + sy < 0 || by + sy > h - 16) continue;
        if (mv[i].dx != sx || mv[i].dy != sy || mv[i].sad != 0) return false;
        tested++;
    }
    return tested > 0;
}

int main() {
    std::vector<me::MotionVector> mv;
    me::Plane pred;
    std::vector<int16_t> res;

    const me::Plane a = noise(80, 64, 1);
    const me::Plane b = noise(80, 64, 2);

    me::full_search(a, a, 8, mv);
    bool zero = true;
    for (const auto& v : mv) zero = zero && v.dx == 0 && v.dy == 0 && v.sad == 0;
    check(zero, "identyczne klatki daja (0,0) i SAD=0");

    const me::Plane flat{80, 64, std::vector<uint8_t>(80 * 64, 100)};
    me::full_search(flat, flat, 8, mv);
    zero = true;
    for (const auto& v : mv) zero = zero && v.dx == 0 && v.dy == 0;
    check(zero, "remis na plaskim obrazie daje (0,0)");

    me::Plane stripes = flat;
    me::Plane shifted = flat;
    for (size_t i = 0; i < stripes.data.size(); i++) {
        stripes.data[i] = (i % 80) % 2 ? 200 : 0;
        shifted.data[i] = (i % 80) % 2 ? 0 : 200;
    }
    me::full_search(stripes, shifted, 8, mv);
    check(mv[6].dx == -1 && mv[6].dy == 0 && mv[6].sad == 0, "remis -1/+1 wybiera mniejsze dx");

    me::full_search(a, b, 8, mv);
    check(minimal_sad(a, b, 8, mv), "SAD zgodny z niezalezna referencja");

    me::compensate(a, mv, pred);
    me::residual(b, pred, res);
    uint64_t sum_res = 0;
    uint64_t sum_sad = 0;
    for (int16_t v : res) sum_res += static_cast<uint64_t>(std::abs(v));
    for (const auto& v : mv) sum_sad += v.sad;
    check(sum_res == sum_sad, "suma |residuum| rowna sumie SAD");

    bool shifts = true;
    const int cases[][2] = {{0, 0}, {3, -2}, {-5, 0}, {0, 7}, {-8, 8}, {8, 8}, {-8, -8}};
    for (const auto& s : cases) shifts = shifts && recovers_shift(s[0], s[1]);
    check(shifts, "znane przesuniecie (dx,dy) daje dokladny wektor i SAD=0");

    const me::Plane low{32, 16, std::vector<uint8_t>(512, 10)};
    const me::Plane high{32, 16, std::vector<uint8_t>(512, 11)};
    const uint64_t same = me::sse_region(low.data.data(), 32, low.data.data(), 32, 32, 16);
    const uint64_t one = me::sse_region(low.data.data(), 32, high.data.data(), 32, 32, 16);
    check(std::isinf(me::psnr_from_sse(same, 512)), "PSNR identycznych klatek to inf");
    check(one == 512 && std::abs(me::psnr_from_sse(one, 512) - 48.1308036) < 1e-6, "PSNR dla roznicy 1 to 48.1308 dB");

    const me::Plane c = noise(160, 128, 4);
    const me::Plane d = noise(160, 128, 5);
    std::vector<me::MotionVector> expected;
    const uint64_t expected_count = me::full_search(c, d, 16, expected, 1, me::Simd::Scalar);
    bool same_all = true;
    for (me::Simd simd : {me::Simd::Scalar, me::Simd::Auto, me::Simd::Sse2, me::Simd::Avx2}) {
        for (int threads : {1, 3, 8}) {
            const uint64_t count = me::full_search(c, d, 16, mv, threads, simd);
            same_all = same_all && count == expected_count && mv.size() == expected.size();
            for (size_t i = 0; same_all && i < mv.size(); i++) {
                same_all = mv[i].dx == expected[i].dx && mv[i].dy == expected[i].dy && mv[i].sad == expected[i].sad;
            }
        }
    }
    check(same_all, "wszystkie warianty SIMD i liczby watkow zgodne ze skalarnym");

    return failures;
}
