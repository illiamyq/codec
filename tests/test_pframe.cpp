#include "pframe_cli.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

#include "me/me.hpp"
#include "video_io.hpp"

namespace {

bool check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        return false;
    }
    return true;
}

bool run_test() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path temp_dir =
        std::filesystem::temp_directory_path() /
        ("mycodec-pframe-test-" + std::to_string(stamp));
    if (!std::filesystem::create_directory(temp_dir)) {
        return check(false, "create temporary test directory");
    }
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code error;
            std::filesystem::remove_all(path, error);
        }
    } cleanup{temp_dir};

    constexpr int width = 32;
    constexpr int height = 16;
    constexpr int frame_count = 2;
    const size_t luma_size = static_cast<size_t>(width) * height;
    const size_t chroma_size =
        static_cast<size_t>((width + 1) / 2) * ((height + 1) / 2);
    const std::vector<uint8_t> frame(luma_size + 2 * chroma_size, 128);
    const std::filesystem::path input_path = temp_dir / "static.y4m";
    {
        std::ofstream input(input_path, std::ios::binary);
        input << "YUV4MPEG2 W" << width << " H" << height
              << " F30:1 Ip A1:1 C420jpeg\n";
        for (int i = 0; i < frame_count; ++i) {
            input << "FRAME\n";
            input.write(
                reinterpret_cast<const char*>(frame.data()),
                static_cast<std::streamsize>(frame.size()));
        }
        if (!input) {
            return check(false, "write test Y4M");
        }
    }

    const std::filesystem::path output_dir = temp_dir / "encoded-gop";
    const pframe::Result result =
        pframe::encode_gop(pframe::Config{input_path, output_dir, 90, 2});
    if (!check(result.frames == frame_count, "frame count") ||
        !check(result.p_frames == frame_count - 1, "P-frame count") ||
        !check(result.output_dir == output_dir, "output directory")) {
        return false;
    }
    if (!check(std::filesystem::is_regular_file(output_dir / "quality.csv"), "quality CSV exists")) {
        return false;
    }

    if (!check(
            std::filesystem::is_regular_file(output_dir / "frame-000000-i.jpg"),
            "I-frame JPEG exists") ||
        !check(
            std::filesystem::is_regular_file(output_dir / "frame-000001-p-residual.jpg"),
            "P-frame residual JPEG exists")) {
        return false;
    }

    const std::filesystem::path mv_path = output_dir / "motion_vectors.mv.bin";
    std::ifstream mv_input(mv_path, std::ios::binary);
    me::MvHeader header{};
    mv_input.read(reinterpret_cast<char*>(&header), sizeof(header));
    const size_t vectors_per_frame =
        static_cast<size_t>((width + 15) / 16) * ((height + 15) / 16);
    const size_t expected_mv_bytes =
        sizeof(me::MvHeader) + vectors_per_frame * sizeof(me::MotionVector);
    if (!check(mv_input.gcount() == sizeof(header), "motion-vector header length") ||
        !check(std::string(header.magic, header.magic + 4) == "MEMV", "motion-vector magic") ||
        !check(header.frames == frame_count - 1, "motion-vector P-frame count") ||
        !check(std::filesystem::file_size(mv_path) == expected_mv_bytes, "motion-vector file size")) {
        return false;
    }

    VideoReader reconstructed;
    std::string error;
    if (!check(
            reconstructed.open((output_dir / "reconstruction.y4m").string(), 0, 0, 0, error),
            "open encoder-side reconstruction")) {
        return false;
    }
    Frame decoded;
    for (int i = 0; i < frame_count; ++i) {
        if (!check(
                reconstructed.next(decoded, error) == FrameReadStatus::frame,
                "read reconstructed frame") ||
            !check(decoded.data == frame, "static GOP reconstruction has no accumulated drift")) {
            return false;
        }
    }
    return check(
        reconstructed.next(decoded, error) == FrameReadStatus::end,
        "reconstruction contains exactly one frame per input frame");
}

}

int main() {
    if (!run_test()) {
        return 1;
    }
    std::cout << "P-frame test passed\n";
    return 0;
}
