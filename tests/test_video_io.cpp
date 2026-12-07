#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include "video_io.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    std::printf("%s: %s\n", ok ? "OK" : "BLAD", name);
    if (!ok) failures++;
}

class TempVideo {
public:
    explicit TempVideo(const std::string& extension) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path() /
                ("mycodec-video-io-" + std::to_string(stamp) + extension);
    }

    ~TempVideo() {
        std::error_code error;
        std::filesystem::remove(path_, error);
    }

    const std::filesystem::path& path() const { return path_; }

    bool write(const std::string& data) const {
        std::ofstream file(path_, std::ios::binary);
        file.write(data.data(), static_cast<std::streamsize>(data.size()));
        return file.good();
    }

private:
    std::filesystem::path path_;
};

void test_y4m_crlf_and_clean_eof() {
    TempVideo input(".y4m");
    const std::string bytes = "YUV4MPEG2 W2 H2 F30:1 C420jpeg\r\nFRAME\r\n" +
                              std::string(6, '\x2a');
    VideoReader reader;
    std::string error;
    const bool opened = input.write(bytes) && reader.open(input.path().string(), 0, 0, 0, error);
    Frame frame;
    const FrameReadStatus first = opened ? reader.next(frame, error) : FrameReadStatus::error;
    const size_t frame_size = frame.data.size();
    const FrameReadStatus end = opened ? reader.next(frame, error) : FrameReadStatus::error;
    check(opened && first == FrameReadStatus::frame && frame_size == 6 &&
              end == FrameReadStatus::end && error.empty(),
          "Y4M CRLF: frame and clean EOF");
}

void test_truncated_y4m_payload() {
    TempVideo input(".y4m");
    const std::string bytes = "YUV4MPEG2 W2 H2 F30:1 C420jpeg\nFRAME\n" +
                              std::string(5, '\x2a');
    VideoReader reader;
    std::string error;
    const bool opened = input.write(bytes) && reader.open(input.path().string(), 0, 0, 0, error);
    Frame frame;
    const FrameReadStatus status = opened ? reader.next(frame, error) : FrameReadStatus::end;
    check(opened && status == FrameReadStatus::error && !error.empty() && frame.data.empty(),
          "Y4M: truncated frame is an error");
}

void test_invalid_y4m_frame_header() {
    TempVideo input(".y4m");
    const std::string bytes = "YUV4MPEG2 W2 H2 F30:1 C420jpeg\nFRAMES\n" +
                              std::string(6, '\x2a');
    VideoReader reader;
    std::string error;
    const bool opened = input.write(bytes) && reader.open(input.path().string(), 0, 0, 0, error);
    Frame frame;
    const FrameReadStatus status = opened ? reader.next(frame, error) : FrameReadStatus::end;
    check(opened && status == FrameReadStatus::error && !error.empty(),
          "Y4M: invalid frame marker is an error");
}

void test_raw_clean_eof() {
    TempVideo input(".rgb");
    VideoReader reader;
    std::string error;
    const bool opened = input.write("") && reader.open(input.path().string(), 1, 1, 30, error);
    Frame frame;
    const FrameReadStatus status = opened ? reader.next(frame, error) : FrameReadStatus::error;
    check(opened && status == FrameReadStatus::end && error.empty(),
          "RGB24: empty input is clean EOF");
}

void test_truncated_raw_frame() {
    TempVideo input(".rgb");
    VideoReader reader;
    std::string error;
    const bool opened = input.write(std::string(2, '\x2a')) &&
                        reader.open(input.path().string(), 1, 1, 30, error);
    Frame frame;
    const FrameReadStatus status = opened ? reader.next(frame, error) : FrameReadStatus::end;
    check(opened && status == FrameReadStatus::error && !error.empty() && frame.data.empty(),
          "RGB24: truncated frame is an error");
}

}

int main() {
    test_y4m_crlf_and_clean_eof();
    test_truncated_y4m_payload();
    test_invalid_y4m_frame_header();
    test_raw_clean_eof();
    test_truncated_raw_frame();
    std::printf(failures == 0 ? "WSZYSTKIE TESTY OK\n" : "BLEDY: %d\n", failures);
    return failures == 0 ? 0 : 1;
}
