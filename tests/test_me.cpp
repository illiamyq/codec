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

    return failures;
}
