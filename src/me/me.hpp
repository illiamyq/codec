#pragma once
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

namespace me {

constexpr int kBlock = 16;
constexpr uint32_t kSadUnset = 0xFFFFFFFFu;

struct MotionVector {
    int16_t dx;
    int16_t dy;
    uint32_t sad;
};
static_assert(sizeof(MotionVector) == 8, "MotionVector");

struct MvHeader {
    char magic[4];
    uint16_t version;
    uint16_t block;
    uint32_t width;
    uint32_t height;
    uint32_t mb_cols;
    uint32_t mb_rows;
    uint32_t radius;
    uint32_t frames;
};
static_assert(sizeof(MvHeader) == 32, "MvHeader");

enum class Simd { Scalar, Auto, Sse2, Avx2 };

struct Plane {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data;
};

struct Stat {
    std::string stage;
    double time_ms = 0.0;
    uint64_t candidates = 0;
    double psnr_y = -1.0;
};

struct RunInfo {
    std::string device;
    int width = 0;
    int height = 0;
    int frames = 0;
    int threads = 1;
    std::string simd = "auto";
};

void pad_luma(const uint8_t* src, int width, int height, Plane& out);
MvHeader make_header(int width, int height, int radius, int frames);
std::string stats_json(const std::vector<Stat>& stats, const RunInfo& info);

uint64_t full_search(const Plane& ref, const Plane& curr, int radius, std::vector<MotionVector>& mv,
                     int threads = 1, Simd simd = Simd::Avx2);
void compensate(const Plane& ref, const std::vector<MotionVector>& mv, Plane& pred);
void residual(const Plane& curr, const Plane& pred, std::vector<int16_t>& res);

uint64_t sse_region(const uint8_t* a, int stride_a, const uint8_t* b, int stride_b, int width, int height);
double psnr_from_sse(uint64_t sse, uint64_t pixels);

void residual_to_luma(const std::vector<int16_t>& res, int width, int height, Plane& out);
void write_y4m_header(std::ostream& out, int width, int height, int fps_num, int fps_den);
void write_y4m_luma(std::ostream& out, const Plane& plane, int width, int height);

}

int run_me(int argc, char** argv);
